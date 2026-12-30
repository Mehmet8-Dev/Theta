"""Compare recorded single-sequence runs. This module never launches an engine."""
import hashlib
import json
import platform
import math
from pathlib import Path


def record(group, row, revision):
    """Attach reproducibility metadata outside the inference interval."""
    if not revision.strip() or not row.get("single_request") or row.get("recovery") or row.get("traced"):
        raise ValueError("Record requires a revision and one uninterrupted, untraced sequence")
    with group.model.path.open("rb") as source:
        model_hash = hashlib.file_digest(source, "sha256").hexdigest()
    workers = []
    for device, stage in zip(group.devices, group.ready, strict=True):
        label = ("mac:" + device.host if hasattr(device, "host") else
                 "android:" + device if device else "host:" + platform.node())
        workers.append([hashlib.sha256(label.encode()).hexdigest(), stage["ready"], stage.get("driver")])
    route = dict(kind="relay" if group.plan.get("usb_bridge") else
                 "usb" if group.usb_peer else "tcp", hub=group.hub,
                 peers=group.plan.get("usb_paths"), bridge=group.plan.get("usb_bridge"),
                 direct=group.plan.get("direct",False))
    return dict(row, revision=revision, model_hash=model_hash, workers=workers, route=route,
                data_transport=group.ready[0].get("data_transport", row["transport"]),
                context=group.spec["context"], precision=group.plan.get("activation","fp32"),
                generation_settings=dict(selection="greedy",limit=group.args.tokens))


def coverage(intervals, span_ns):
    """Union of exposed waits in one clock domain, after subtracting compute."""
    if intervals is None or not span_ns or span_ns < 0:
        return None
    total = end = 0
    for start, stop in sorted(intervals):
        if not (0 <= start <= stop <= span_ns):
            raise ValueError("Wait falls outside the decode interval")
        total += max(0, stop - max(end, start))
        end = max(end, stop)
    return total / span_ns


def compare(current, references):
    """Require the same immutable workload and matching distributed route."""
    fields = ("model_hash","precision","context","input_ids","tokens","generation_settings")
    def valid(row):
        rate = row.get("decode_tps")
        return (row.get("single_request") is True and row.get("workers")
                and not row.get("recovery") and not row.get("traced")
                and all(row.get(key) is not None for key in fields)
                and len(row["tokens"]) >= 2 and row.get("revision")
                and isinstance(rate,(int,float)) and math.isfinite(rate) and rate > 0)

    if not valid(current) or current.get("transport") != "tcp-mtls":
        raise ValueError("Missing comparable TCP record")
    distributed = len(current["workers"]) > 1
    comparable = [r for r in references if valid(r) and all(r[k]==current[k] for k in fields)]
    singles = [r["decode_tps"] for r in comparable if len(r["workers"]) == 1
               and r["workers"][0] in current["workers"]]
    if any(not any(r["workers"] == [worker] for r in comparable)
           for worker in current["workers"]):
        singles = []
    old = [r["decode_tps"] for r in comparable if r.get("transport")=="quic-mtls"
           and r["workers"]==current["workers"] and r.get("route")
           and r["route"]==current.get("route")]
    def target(samples, minimum, strict=False):
        if not samples or not distributed:
            return None
        ratio = current["decode_tps"]/max(samples)
        return dict(ratio=ratio, passed=ratio>minimum if strict else ratio>=minimum)

    spans = current.get("exposed_waits_ns")
    share = coverage(spans,current.get("stage_decode_ns")) if distributed else None
    return dict(single=target(singles,1,True),previous=target(old,2),
                communication=None if share is None else dict(fraction=share,passed=share<0.10))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("current",type=Path)
    parser.add_argument("references",type=Path)
    args=parser.parse_args()
    print(json.dumps(compare(json.loads(args.current.read_text()),json.loads(args.references.read_text()))))
