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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("devices", nargs="+")
    parser.add_argument("--hub", default="127.0.0.1")
    parser.add_argument(
        "--cases", nargs="+", choices=["phone", "tablet", "pipeline", "tp50", "tp75", "independent"]
    )
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--tokens", type=int, default=100)
    parser.add_argument("--ffn-blocks", type=int, help="Override FFN split in tensor cases")
    parser.add_argument("--memory", default="1536")
    args = parser.parse_args()
    cases = args.cases or (
        ["phone"] if len(args.devices) == 1 else ["phone", "tp75", "tablet", "tp50", "pipeline"]
    )
    check(
        len(args.devices) in (1, 2) and (len(args.devices) == 2 or cases == ["phone"]),
        "Expected phone and optional tablet",
    )
    check(len(set(args.devices)) == len(args.devices), "Use distinct Android serials")
    check(1 <= args.repeat <= 1000 and 2 <= args.tokens <= 100, "Invalid repeat or token count")
    dist = Path(os.getenv("CARGO_TARGET_DIR", ROOT / "target"))
    arm = dist / "aarch64-linux-android/release/examples/stage"
    model = Model(args.model)
    with args.model.open("rb") as src:
        emit(
            sha256=hashlib.file_digest(src, "sha256").hexdigest(),
            stage_sha256=hashlib.sha256(arm.read_bytes()).hexdigest(),
            context=128,
            window=1,
            tokens=args.tokens,
        )
    prompt = "Once upon a time"
    reference = None

    def make_group(devices, case="phone"):
        opts = argparse.Namespace(
            android=devices,
            android_only=True,
            hub=args.hub,
            ranks=1,
            apk=False,
            backends="vulkan",
            context=128,
            memory=args.memory,
            hybrid=False,
            profile=None,
            tensor=case.startswith("tp"),
            ffn_blocks=args.ffn_blocks if case.startswith("tp") else None,
            tensor_percent=int(case[2:]) if case.startswith("tp") else None,
            window=1,
        )
        return Group(ROOT, dist / "release/examples/stage", arm, model, opts)

    for case in cases:
        if case == "independent":
            independent(make_group, args.devices, prompt, args.tokens, args.repeat)
            continue
        devices = {"phone": args.devices[:1], "tablet": args.devices[1:]}.get(case, args.devices)
        start = time.monotonic()
        with make_group(devices, case) as group:
            emit(
                case=case,
                setup_s=time.monotonic() - start,
                ready=group.ready,
                cuts=group.plan["cuts"],
                layout=group.plan["tensor_layout"],
                profiles=group.profiles,
            )
            warm = group.generate(prompt, args.tokens)
            emit(case=case, warmup_s=warm["total_s"])
            if reference is None:
                reference = warm["tokens"]
            measurements = []
            for i in range(args.repeat):
                group.args.trace_position = len(warm["input_ids"]) if i % 2 else None
                row = group.generate(prompt, args.tokens)
                match = row["tokens"] == reference
                emit(case=case, iteration=i, matches_reference=match, **row)
                measurements.append(
                    {
                        "traced": group.args.trace_position is not None,
                        "matches_reference": match,
                        **{k: row[k] for k in ("total_s", "decode_tps", "ttft_s", "interval_s")},
                    }
                )
            end = time.monotonic()
        emit(case=case, shutdown_s=time.monotonic() - end, summary=summarize(measurements))


if __name__ == "__main__":
    main()
