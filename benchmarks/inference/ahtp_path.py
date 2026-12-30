"""Reconstruct the serial stage dependency graph from one sampled position."""

import fileinput
import json
from graphlib import TopologicalSorter


def gpu_operators(events):
    operators = {}
    for event in events:
        stats = event.get("gpu")
        if not stats:
            continue
        op = operators.setdefault(event["op"], {"calls": 0})
        op["calls"] += 1
        for name in ("write_bytes", "readback_bytes", "copy_bytes", "wait_ns",
                     "submit_ns", "submits", "kernel_ns"):
            value = stats.get(name)
            old = op.get(name, 0)
            op[name] = None if value is None or old is None else old + value
    return operators


def critical_path(profiles):
    """Estimate the longest service path with zero transit and simultaneous starts.

    Only durations cross rank boundaries. Receive spans include peer work so their
    observed wait cannot also be charged to the sender's critical path.
    """
    if len(profiles) not in (1, 2):
        raise ValueError("Expected a single rank or a pair")
    position = profiles[0]["trace"]["position"]
    nodes, deps, sends, receives, ranks = {}, {}, {}, {}, []
    for rank, profile in enumerate(profiles):
        trace = profile["trace"]
        if (
            profile["rank"] != rank
            or profile["epoch"] != profiles[0]["epoch"]
            or trace["dropped"]
            or trace["position"] != position
            or not trace["events"]
        ):
            raise ValueError("Incomplete or mismatched traces")
        gpu = [e["gpu"] for e in trace["events"] if e.get("gpu")]
        events = [e for e in trace["events"] if not e["op"].startswith("gpu_")]
        if not events:
            raise ValueError("Missing outer spans")
        sends[rank], receives[rank] = [], []
        end = events[0]["start_ns"]
        gaps = 0
        for i, event in enumerate(events):
            gap = event["start_ns"] - end
            if gap < 0 or event["duration_ns"] < 0:
                raise ValueError("Overlapping outer spans")
            gaps += gap
            end = event["start_ns"] + event["duration_ns"]
            key = rank, i
            nodes[key] = event
            deps[key] = [(rank, i - 1)] if i else []
            if event["op"] == "send":
                sends[rank].append(key)
            if event["op"] == "receive_wait":
                receives[rank].append(key)
        totals = {
            k: sum(g[k] for g in gpu)
            for k in (
                "write_bytes",
                "readback_bytes",
                "copy_bytes",
                "submits",
                "submit_ns",
                "wait_ns",
                "kernel_ns",
            )
            if gpu and all(g.get(k) is not None for g in gpu)
        }
        ranks.append(
            {
                "rank": rank,
                "span_ns": end - events[0]["start_ns"],
                "gap_ns": gaps,
                "gpu": totals,
                "gpu_by_op": gpu_operators(trace["events"]),
                "ack_done_ns": next((e["start_ns"] + e["duration_ns"] for e in events
                                     if e["op"] == "token_sync"), None),
                "receive_ns": sum(nodes[k]["duration_ns"] for k in receives[rank]),
                "sync_ns": sum(e["duration_ns"] for e in events if e["op"] == "token_sync"),
            }
        )
    exchanges = []
    for rank, outgoing in sends.items():
        for source, dest in zip(outgoing, receives.get(1 - rank, []), strict=True):
            if any(nodes[source][k] != nodes[dest][k] for k in ("layer", "bytes")):
                raise ValueError("Mismatched exchange")
            tx, rx = nodes[source], nodes[dest]
            if tx.get("step") != rx.get("step"):
                raise ValueError("Mismatched exchange step")
            accepted = tx.get("accepted_offset_ns")
            if accepted is not None and not 0 <= accepted <= tx["duration_ns"]:
                raise ValueError("Invalid send timestamp")
            offsets = rx.get("receive_offsets_ns")
            if offsets is not None and not (0 <= offsets[0] <= offsets[1] <= rx["duration_ns"]):
                raise ValueError("Invalid receive timestamps")
            # Timestamps stay on the endpoint that recorded them. FIN is local
            # stream completion and does not imply delivery or a transport ACK.
            before = profiles[rank]["trace"]["events"]
            gpu_end = max((e["start_ns"] + e["duration_ns"] for e in before
                           if e.get("gpu") and e["start_ns"] + e["duration_ns"] <= tx["start_ns"]
                           and e["layer"] == tx["layer"]), default=None)
            exchanges.append(dict(
                step=tx.get("step"), layer=tx["layer"], bytes=tx["bytes"],
                sender=rank, receiver=dest[0], gpu_host_ready_ns=gpu_end,
                tx_accepted_ns=tx["start_ns"] + accepted if accepted is not None else None,
                tx_start_ns=tx["start_ns"], tx_finish_ns=tx["start_ns"] + tx["duration_ns"],
                rx_done_ns=rx["start_ns"] + rx["duration_ns"],
                wait_first_ns=offsets[0] if offsets else None,
                payload_ns=offsets[1] - offsets[0] if offsets else None,
                verify_ns=rx["duration_ns"] - offsets[1] if offsets else None,
            ))
            deps[dest].append(source)
    if len(profiles) == 1 and receives[0]:
        raise ValueError("Missing peer")
    costs, previous = {}, {}
    for key in TopologicalSorter(deps).static_order():
        pred = max(deps[key], key=costs.get, default=None)
        previous[key] = pred
        e = nodes[key]
        costs[key] = costs.get(pred, 0) + (
            0 if e["op"] in ("receive_wait", "token_sync") else e["duration_ns"]
        )
    key = max(k for k in nodes if k[0] == 0)
    estimate = costs[key]
    path = []
    while key is not None:
        e = nodes[key]
        if e["op"] not in ("receive_wait", "token_sync"):
            path.append(
                {"rank": key[0], "op": e["op"], "layer": e["layer"], "ns": e["duration_ns"]}
            )
        key = previous[key]
    return {
        "position": position,
        "ranks": ranks,
        "exchanges": exchanges,
        "epoch": profiles[0]["epoch"],
        "service_ns": estimate,
        "residual_ns": ranks[0]["span_ns"] - ranks[0]["sync_ns"] - estimate,
        "top_three": sorted(path, key=lambda e: e["ns"], reverse=True)[:3],
        "path": path[::-1],
    }


if __name__ == "__main__":
    with fileinput.input() as lines:
        for line in lines:
            row = json.loads(line)
            if row.get("profile") and row["profile"][0]["trace"]["position"] is not None:
                print(
                    json.dumps(
                        {
                            "case": row.get("case"),
                            "iteration": row.get("iteration"),
                            **critical_path(row["profile"]),
                        }
                    )
                )
