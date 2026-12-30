"""Versioned local operator observations. One transaction per verified request."""
import hashlib
import json
import platform
import sqlite3
from collections import defaultdict
from statistics import median

from .gguf import check


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def bucket(context):
    check(type(context) is int and context > 0, "Expected positive context")
    return 1 << (context - 1).bit_length()


def identity(model, spec, serial, backend, driver, kernel):
    formats = sorted((name, list(shape), kind) for name, (shape, kind, _) in model.tensors.items())
    machine = serial or (platform.node(), platform.machine(), platform.processor())
    return dict(device=digest(machine), backend=backend, driver=driver, kernel=kernel,
                model=digest([formats, spec["dim"], spec["heads"], spec["kv"], spec["ffn"]]))


def widths(plan, rank, layer):
    spec = plan["spec"]
    kv, hidden = spec["kv"], spec["ffn"]
    layout = plan["tensor_layout"]
    if layer is not None and layout:
        if not layout.get("replicate_attention"):
            cut = layout["kv_cut"]
            kv = kv - cut if rank else cut
        cut = layout["ffn_cuts"][layer]
        hidden = hidden - cut if rank else cut
    elif layer == 0 and plan["split"]:
        hidden = plan["split"][rank+1] - plan["split"][rank]
    return kv, hidden


def observations(plan, rank, report):
    check(report["dropped"] == 0 and report["events"], "Incomplete operator profile")
    spec = plan["spec"]
    for event in report["events"]:
        rows = event["rows"]
        check(rows and all(len(r) == 3 and r[2] in ("prefill", "decode", "draft") for r in rows),
              "Invalid calibration rows")
        phases = {row[2] for row in rows}
        phase = next(iter(phases)) if len(phases) == 1 else "mixed"
        context = bucket(max(row[1] for row in rows) + 1)
        check(not event["invalid_timestamps"], "Invalid GPU timestamps")
        layer = event["layer"]
        kind = event["op"]
        kv, hidden = widths(plan, rank, layer)
        check(rows and 0 < kv <= spec["kv"] and 0 < hidden <= spec["ffn"], "Invalid sample")
        base = (phase, context, len(rows))
        # Host observation includes the enqueue call. A worker's ready time
        # includes map and copy, so adding poll/submit/wait would double count.
        service = (event["ready_ns"] - event["queue_ns"]
                   if event["ready_ns"] is not None else event["encode_ns"])
        check(type(service) is int and service >= 0, "Invalid completion time")
        if service:
            yield (*base, layer, kv, hidden, kind, "service", 0, service)
        for counter in ("admission_ns", "upload_ns", "queue_ns", "submit_ns", "poll_ns", "map_ns", "wait_ns",
                        "write_bytes", "readback_bytes", "copy_bytes", "host_copy_bytes",
                        "mapped_in", "mapped_out"):
            value = event[counter]
            check(type(value) is int and value >= 0, "Invalid counter")
            yield (*base, layer, kv, hidden, kind, counter, 0, value)
        # Fused QKV and gate/up stay fused. GPU times never replace a host
        # span by adding nested kernel durations to that span.
        start, stop = plan["cuts"][rank:rank+2] if kind == "decoder" else (0, 0)
        cursor = layer
        next_layer = start
        layer_ns = 0
        for op, width, ns in event["operators"]:
            check(type(ns) is int and ns >= 0, "Invalid operation time")
            if kind == "decoder" and op == "layer_norm":
                check(cursor is None and next_layer < stop, "Invalid resident layer")
                cursor = next_layer
                next_layer += 1
                layer_ns = 0
            yield (*base, cursor, kv, hidden, kind, op, width, ns)
            if kind == "decoder" and cursor is not None:
                if op not in ("copy", "host_copy", "publish"):
                    layer_ns += ns
                if op == "ffn_residual":
                    if layer_ns:
                        yield (*base, cursor, kv, hidden, "resident_kernel", "service", 0, layer_ns)
                    cursor = None
        if kind == "decoder" and next_layer != start:
            check(cursor is None and next_layer == stop, "Incomplete resident timestamps")


class CostTable:
    def __init__(self, path):
        # The scheduler owns the group after initial admission on the CLI thread.
        # A single worker serializes lookups and writes for this connection.
        self.db = sqlite3.connect(path, timeout=10, check_same_thread=False)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS theta_cost_v1(
                id INTEGER PRIMARY KEY, device TEXT, backend TEXT, driver TEXT, kernel TEXT,
                model TEXT, phase TEXT, context INTEGER, rows INTEGER, layer INTEGER,
                kv INTEGER, hidden INTEGER, path TEXT, op TEXT, width INTEGER, value INTEGER,
                captured_at TEXT DEFAULT CURRENT_TIMESTAMP);
            CREATE INDEX IF NOT EXISTS theta_match ON theta_cost_v1
                (device,backend,model,phase,context,rows,driver,kernel,path,op);
        """)

    def close(self):
        self.db.close()

    def record(self, identities, plan, profiles):
        if any((profile.get("thermal") or {}).get("limited") for profile in profiles):
            return "thermal_limit"
        with self.db:
            for rank, (key, profile) in enumerate(zip(identities, profiles, strict=True)):
                check(rank == profile["rank"], "Mismatched calibration rank")
                samples = observations(plan, rank, profile["operator_profile"])
                self.db.executemany("""
                    INSERT INTO theta_cost_v1
                    (device,backend,driver,kernel,model,phase,context,rows,layer,kv,hidden,path,op,width,value)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    ((key["device"], key["backend"], key["driver"], key["kernel"],
                      key["model"], *row) for row in samples))

        return "recorded"

    def lookup(self, key, spec, phase, context, rows):
        check(phase in ("prefill", "decode") and 1 <= rows <= 4, "Invalid cost selection")
        args = (key["device"], key["backend"], key["model"], phase, bucket(context), rows)
        match = "device=? AND backend=? AND model=? AND phase=? AND context=? AND rows=?"
        versions = (key["driver"], key["kernel"])
        stale = self.db.execute("SELECT EXISTS(SELECT 1 FROM theta_cost_v1 WHERE " + match +
                                " AND (driver<>? OR kernel<>?))", args + versions).fetchone()[0]
        samples = defaultdict(list)
        for layer, hidden, path, ns in self.db.execute(
                "SELECT layer,hidden,path,value FROM theta_cost_v1 WHERE " + match +
                " AND driver=? AND kernel=? AND kv=? AND op='service' AND layer IS NOT NULL"
                " AND path IN ('attention','ffn','tensor_layer','resident_kernel') ORDER BY id DESC",
                args + versions + (spec["kv"],)):
            values = samples[layer, hidden, path]
            if len(values) < 31 and type(ns) is int and ns > 0:
                values.append(ns)
        shards = defaultdict(lambda: defaultdict(list))
        for layer, kv, hidden, path, ns in self.db.execute(
                "SELECT layer,kv,hidden,path,value FROM theta_cost_v1 WHERE " + match +
                " AND driver=? AND kernel=? AND op='service' AND path IN ('attention','ffn','logits')"
                " ORDER BY id DESC", args + versions):
            values = shards[f"{layer}/{kv}/{hidden}"][path]
            if len(values)<31 and type(ns) is int and ns>0:
                values.append(ns)
        shard_costs = {k: {op:round(median(v)) for op,v in samples.items() if v}
                       for k,samples in shards.items()}
        logits = shard_costs.pop(f"None/{spec['kv']}/{spec['ffn']}", {}).get("logits",0)
        costs, sources, capacity = {}, {}, {}
        for layer, hidden in sorted({(l, h) for l, h, _ in samples}):
            def cost(name):
                values = samples.get((layer, hidden, name))
                return round(median(values)) if values else None

            if hidden < spec["ffn"] and cost("tensor_layer"):
                measured, source = cost("tensor_layer"), "tensor_layer"
            elif hidden == spec["ffn"] and cost("resident_kernel"):
                measured, source = cost("resident_kernel"), "resident_kernel"
            elif cost("attention") and cost("ffn"):
                measured, source = cost("attention") + cost("ffn"), "attention+ffn"
            else:
                continue
            projections = 2 * spec["dim"] * (spec["heads"] + spec["kv"]) // spec["heads"]
            work = rows * spec["dim"] * (projections + 3 * hidden)
            costs.setdefault(str(layer), {})[str(hidden)] = measured
            sources.setdefault(str(layer), {})[str(hidden)] = source
            capacity.setdefault(str(layer), {})[str(hidden)] = work / measured
        return dict(layer_costs=costs, shard_costs=shard_costs, logits_ns=logits, cost_sources=sources, projection_macs_per_ns=capacity,
                    stale_costs=bool(stale), cost_phase=phase, cost_rows=rows,
                    cost_context=bucket(context))
