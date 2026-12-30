"""Android-only AHTP comparison. Run as python -m benchmarks.inference.ahtp."""

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from queue import Empty, Queue
from statistics import median

from theta_model.gguf import Model, check
from theta_model.runtime import Group
from theta_model.plan import TensorBudgetError

ROOT = Path(__file__).resolve().parents[2]


def emit(**fields):
    print(json.dumps(fields), flush=True)


def summarize(rows):
    """Use only untraced requests as the baseline. Never pool different outputs."""
    if not rows or not all(r["matches_reference"] for r in rows):
        return {"comparable": False}
    plain = [r for r in rows if not r["traced"]]
    traced = [r for r in rows if r["traced"]]
    baseline = median(r["total_s"] for r in plain)
    return {
        "comparable": True,
        "baseline_count": len(plain),
        "trace_count": len(traced),
        "median_total_s": baseline,
        "median_ttft_s": median(r["ttft_s"] for r in plain)
        if plain[0]["ttft_s"] is not None
        else None,
        "median_decode_tps": median(r["decode_tps"] for r in plain)
        if plain[0]["decode_tps"] is not None
        else None,
        "median_interval_s": {
            p: median(r["interval_s"][p] for r in plain)
            if plain[0]["interval_s"][p] is not None
            else None
            for p in ("p50", "p95", "p99")
        },
        "trace_delta_pct": 100 * (median(r["total_s"] for r in traced) / baseline - 1)
        if traced
        else None,
    }


def independent(make_group, devices, prompt, count, requests):
    """Measure a finite burst. Both resident groups pull from one FIFO."""
    with ExitStack() as stack:
        groups = [stack.enter_context(make_group([serial])) for serial in devices]
        warm = [g.generate(prompt, count)["tokens"] for g in groups]
        check(warm[0] == warm[1], "Independent groups disagree on warm-up")
        for active in (1, 2):
            pending = Queue()
            for seq in range(requests):
                pending.put(seq)

            def worker(index, queue, start):
                rows = []
                while True:
                    try:
                        seq = queue.get_nowait()
                    except Empty:
                        return rows
                    wait = time.monotonic() - start
                    row = groups[index].generate(prompt, count)
                    rows.append(
                        {
                            "seq": seq,
                            "device": index,
                            "queue_s": wait,
                            "finish_s": time.monotonic() - start,
                            "tokens": len(row["tokens"]),
                            "match": row["tokens"] == warm[0],
                        }
                    )

            with ThreadPoolExecutor(max_workers=active) as pool:
                start = time.monotonic()
                tasks = [pool.submit(worker, i, pending, start) for i in range(active)]
                result = [row for task in tasks for row in task.result()]
            wall = max(r["finish_s"] for r in result)
            emit(
                case="independent",
                groups=active,
                wall_s=wall,
                aggregate_tps=sum(r["tokens"] for r in result) / wall,
                requests=sorted(result, key=lambda r: r["seq"]),
            )


def schedule(cases, repeat):
    if not cases:
        return
    for i in range(repeat):
        offset = i % len(cases)
        for case in cases[offset:] + cases[:offset]:
            yield i, case


def counters(row):
    positions = len(row["input_ids"]) + len(row["tokens"]) - 1
    reports = row["profile"]
    check(len(reports) == 2, "Expected both tensor ranks")
    expected = positions * 22 * (1 if reports[0]["replicated_attention"] else 2)
    actual = [r["all_reduce"] for r in reports]
    sent = [r["activation_tx"]["bytes"] for r in reports]
    return dict(
        positions=positions,
        expected_all_reduce=expected,
        fp32_bytes_per_direction=expected * 8192,
        actual=actual,
        sent_bytes=sent,
        valid=actual == [expected] * 2 and sent == [expected * 8192] * 2,
    )



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("devices", nargs="+")
    parser.add_argument("--hub", default="127.0.0.1")
    parser.add_argument(
        "--cases", nargs="+", choices=["phone", "phone2", "tablet", "pipeline", "tp50", "tp75", "independent"]
    )
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--tokens", type=int, default=100)
    parser.add_argument("--ffn-blocks", type=int, help="Override FFN split in tensor cases")
    parser.add_argument("--memory", default="1536")
    args = parser.parse_args()
    cases = args.cases or (
        ["phone"] if len(args.devices) == 1 else ["phone", "tp75", "phone2", "tp50", "pipeline"]
    )
    check(
        len(args.devices) in (1, 2) and (len(args.devices) == 2 or cases == ["phone"]),
        "Expected phone and optional second phone",
    )
    check(len(set(args.devices)) == len(args.devices), "Use distinct Android serials")
    check(1 <= args.repeat <= 1000 and 2 <= args.tokens <= 100, "Invalid repeat or token count")
    check(len(args.memory.split(",")) in (1, len(args.devices)), "Expected one budget or one per phone")
    cases = ["phone2" if c == "tablet" else c for c in cases]
    check(len(set(cases)) == len(cases), "Duplicate case")
    dist = Path(os.getenv("CARGO_TARGET_DIR", ROOT / "target"))
    arm = dist / "aarch64-linux-android/release/examples/stage"
    model = Model(args.model)
    spec = model.spec(128)
    with args.model.open("rb") as src:
        emit(
            sha256=hashlib.file_digest(src, "sha256").hexdigest(),
            stage_sha256=hashlib.sha256(arm.read_bytes()).hexdigest(),
            prompt="Once upon a time", memory=args.memory, hub=args.hub,
            context=128,
            window=1,
            tokens=args.tokens,
        )
    prompt = "Once upon a time"
    reference = None

    budgets = args.memory.split(",")
    if len(budgets) == 1:
        budgets *= len(args.devices)
    memory = dict(zip(args.devices, budgets, strict=True))

    def make_group(devices, case="phone"):
        opts = argparse.Namespace(
            android=devices,
            android_only=True,
            hub=args.hub,
            ranks=1,
            apk=False,
            backends="vulkan",
            context=128,
            memory=",".join(memory[d] for d in devices),
            hybrid=False,
            profile=None,
            tensor=case.startswith("tp"),
            ffn_blocks=args.ffn_blocks if case.startswith("tp") else None,
            tensor_percent=int(case[2:]) if case.startswith("tp") else None,
            window=1,
        )
        return Group(ROOT, dist / "release/examples/stage", arm, model, opts)

    if "independent" in cases:
        independent(make_group, args.devices, prompt, args.tokens, args.repeat)
        cases.remove("independent")
    measurements = {case: [] for case in cases}
    skipped = set()
    for i, case in schedule(cases, args.repeat):
        if case in skipped:
            continue
        devices = {"phone": args.devices[:1], "phone2": args.devices[1:]}.get(case, args.devices)
        start = time.monotonic()
        with ExitStack() as stack:
            try:
                group = stack.enter_context(make_group(devices, case))
            except TensorBudgetError as error:
                skipped.add(case)
                measurements[case].clear()
                emit(case=case, iteration=i, skipped=str(error))
                continue
            emit(
                case=case,
                iteration=i,
                setup_s=time.monotonic() - start,
                ready=group.ready,
                cuts=group.plan["cuts"],
                layout=group.plan["tensor_layout"],
                profiles=group.profiles,
            )
            warm = group.generate(prompt, args.tokens)
            emit(case=case, iteration=i, warmup_s=warm["total_s"])
            if reference is None:
                reference = warm["tokens"]
            position = None
            for traced in (False, True):
                if traced and position is None:
                    break
                group.args.trace_position = position
                row = group.generate(prompt, args.tokens)
                position = row["slow_decode_position"]
                audit = counters(row) if case.startswith("tp") and spec["layers"] == 22 and spec["dim"] == 2048 else None
                match = warm["tokens"] == row["tokens"] == reference
                emit(case=case, iteration=i, traced=traced, counters=audit, matches_reference=match, **row)
                measurements[case].append(
                    {
                        "traced": group.args.trace_position is not None,
                        "matches_reference": match and (audit is None or audit["valid"]),
                        **{k: row[k] for k in ("total_s", "decode_tps", "ttft_s", "interval_s")},
                    }
                )
            end = time.monotonic()
        emit(case=case, iteration=i, shutdown_s=time.monotonic() - end)
    for case, rows in measurements.items():
        emit(case=case, summary=summarize(rows))


if __name__ == "__main__":
    main()
