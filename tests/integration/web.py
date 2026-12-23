"""Isolated browser, four peers and a hub. Run via c2-restart.sh --web."""
import json
import os
import sys
import time
import subprocess as sp
from contextlib import ExitStack
from pathlib import Path
from pairing import approve, listen, endpoint, server
from membership import wait_until, cli


def launch(*args, **env):
    proc = sp.Popen(args, env=dict(os.environ, **env))
    stack.callback(proc.wait, timeout=5)
    stack.callback(proc.terminate)
    return proc


def ready(count):
    return wait_until(lambda s: sum(n["state"] == "Ready" for n in s["nodes"]) == count)


with ExitStack() as stack:
    root = Path(os.environ["C2_DATA_DIR"])
    addr, hub = endpoint(), endpoint()
    identities = []
    n0 = "--n0" in sys.argv
    matmul = "--matmul" in sys.argv
    for i in range(2 if n0 or matmul else 5):
        pem = root / f"{i}.pem"
        with listen("pair") as (proc, invite):
            identities.append((approve(proc, invite, pem), pem))
    controller = launch(server, C2_GRPC_ADDR=addr)
    for _ in range(80):
        if (root / "control.sock").exists():
            break
        time.sleep(.25)
    wait_until(lambda _: True)
    workers = [launch(server.parent / "worker-daemon", addr, pem,
                      **({"WORKER_QUIC_ADDR": hub} if i == 0 else {}))
               for i, (_, pem) in enumerate(identities)]
    ready(len(workers))
    node = identities[0][0]
    weighted = "--weighted" in sys.argv
    profile_path = root / "partition.json"
    profiles = {"source": "synthetic", "hub": node, "block": 1, "nodes": {
        key: {"compute_ns_per_k": cost, "reduce_network_ns": 5 if i else 0,
              "allreduce_network_ns": 10 if i else 0, "slice_bytes": 576}
        for i, ((key, _), cost) in enumerate(zip(identities, [10, 30, 60, 60, 60]))
    }}
    if weighted:
        def reject(reason):
            client = server.parent / "infer-cli"
            result = sp.run([client, "weighted-reduce", node, hub, identities[1][0]],
                            timeout=5, capture_output=True, text=True)
            assert result.returncode and reason in json.loads(result.stdout)["error"], result
            assert cli("nodes")["plan"] is None

        reject("requires partition.json")
        profile_path.write_text(json.dumps(dict(profiles, block=3)))
        reject("alignment")
        profile_path.write_text(json.dumps(dict(profiles, nodes={})))
        reject("missing profile")
        profiles["nodes"][node]["slice_bytes"] = 71
        profile_path.write_text(json.dumps(profiles))
        reject("cannot fit")
        profiles["nodes"][node]["slice_bytes"] = 576
    if weighted or "--sum" in sys.argv:
        splits = ([0, 6, 8], [0, 5, 7, 8], [0, 3, 5, 6, 7, 8]) if weighted else (
            [0, 4, 8], [0, 3, 6, 8], [0, 2, 4, 6, 7, 8])
        for offsets in splits:
            peers = [p for p, _ in identities[1:len(offsets)-1]]
            for kind in ("reduce", "allreduce"):
                broadcast = kind == "allreduce"
                if weighted:
                    profiles["block"] = 2 if len(peers) == 1 else 1
                    profile_path.write_text(json.dumps(profiles))
                plan = cli(("weighted-" if weighted else "") + kind, node, hub, *peers)["plan"]
                if weighted:
                    profile_path.unlink()  # Prepared plans never re-read changed inputs.
                assert plan["participants"] == [node, *peers]
                wait_until(lambda s: s["plan"]["state"] == "Prepared")
                cli("start", plan["id"])
                result = wait_until(lambda s: s["plan"]["state"] in ("Completed", "Failed"))["plan"]
                assert result["state"] == "Completed" and result["id"] == plan["id"], result
                g = result["graph"]
                assert g["shape"] == [4, 8, 7] and g["seed"] == 42
                assert g["kind"] == kind and g["inner_offsets"] == offsets
                assert g["plan_hash"] == plan["graph"]["plan_hash"]
                if weighted:
                    comparison = g["partition"]
                    assert comparison == plan["graph"]["partition"]
                    assert comparison["source"] == "synthetic"
                    assert comparison["equal_ns"] == (130 if broadcast else 125)
                    assert comparison["weighted_ns"] == (70 if broadcast else 65)
                    assert comparison["block"] == profiles["block"]
                else:
                    assert g["partition"] is None
                assert g["wire_bytes"] == len(peers) * (352 if broadcast else 240)
                assert len(g["ranks"]) == len(offsets) - 1
                for i, r in enumerate(g["ranks"]):
                    assert r["inner"] == offsets[i:i+2]
                    assert r["steps"] == ([1, 2, 3, 4] if broadcast else [1, 2, 3])
                    assert r["remaining_bytes"] == 0 and 0 < r["peak_bytes"] <= 65536
                    if broadcast or i == 0:
                        assert 0 <= r["max_abs_error"] <= 9e-5
                        assert r["output_sha256"] == g["ranks"][0]["output_sha256"]
                    else:
                        assert r["max_abs_error"] is None
                if not broadcast:
                    digest = g["ranks"][0]["output_sha256"]
                else:
                    assert digest == g["ranks"][0]["output_sha256"]
                print(json.dumps(result), flush=True)
        sys.exit(0)
    if matmul:
        peer = identities[1][0]
        plan = cli("matmul", node, hub, peer)["plan"]
        assert plan["participants"] == [node, peer]
        wait_until(lambda s: s["plan"]["state"] == "Prepared")
        cli("start", plan["id"])
        cli("start", plan["id"])
        result = wait_until(lambda s: s["plan"]["state"] in ("Completed", "Failed"))["plan"]
        assert result["state"] == "Completed" and result["id"] == plan["id"], result
        g = result["graph"]
        assert g["shape"] == [4, 8, 7] and g["seed"] == 42 and g["wire_bytes"] == 192
        assert g["plan_hash"] == plan["graph"]["plan_hash"]
        assert [r["columns"] for r in g["ranks"]] == [[0, 3], [3, 7]]
        assert 0 <= g["ranks"][0]["max_abs_error"] <= 9e-5
        for r in g["ranks"]:
            assert r["remaining_bytes"] == 0 and 0 < r["peak_bytes"] <= 65536
            assert r["steps"] == [1, 2, 3] and len(r["output_sha256"]) == 64
        print(json.dumps(result), flush=True)
        sys.exit(0)
    if n0:
        sp.run(["python3", "-B", "benchmarks/network/experiment.py", "N0", node, hub,
                "--peers", "1"], check=True)
        sys.exit(0)
    profile_path.write_text(json.dumps(profiles))
    sp.run(["node", "apps/dashboard/check.mjs", node, hub, endpoint(),
            str((server.parent / "infer-cli").resolve())], check=True, timeout=75)
    run = cli("plan", "16777216", node, hub, "1000")["plan"]
    wait_until(lambda s: s["plan"]["state"] == "Prepared")
    cli("start", run["id"])
    wait_until(lambda s: s["plan"]["state"] == "Running")
    workers[-1].kill()
    wait_until(lambda s: s["plan"]["state"] == "Failed")
    ready(4)
    sp.run(["python3", "-B", "benchmarks/network/run.py", node, hub,
            "--peers", "3", "--rounds", "3", "--bytes", "8192"], check=True)
    new = cli("nodes")["plan"]
    assert new["id"] != run["id"] and identities[-1][0] not in new["participants"]
    print("Linux: peer loss and recovery with a new group passed")

    crash = cli("plan", "16777216", node, hub, "1000")["plan"]
    wait_until(lambda s: s["plan"]["state"] == "Prepared")
    cli("start", crash["id"])
    time.sleep(3)
    assert cli("nodes")["plan"]["state"] == "Running"
    controller.kill()
    controller.wait(timeout=5)
    launch(server, C2_GRPC_ADDR=addr)
    time.sleep(2)
    current = wait_until(lambda s: s["epoch"] > 1, timeout=35)
    assert current["plan"] is None
    assert sp.run([server.parent / "infer-cli", "start", crash["id"]],
                  capture_output=True, timeout=5).returncode != 0
    print("K08: stale Start rejected after real C2 crash", crash["id"])
