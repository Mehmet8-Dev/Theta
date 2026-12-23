#!/usr/bin/env python3
"""Collect one topology at a time, preserving failures and verified timings."""
import argparse
import csv
import ipaddress
import json
import os
from pathlib import Path
import platform
import subprocess
import time
from run import cli, wait


def trial(args, size, rounds, warm, repetition, group):
    before = cli("nodes")
    start = time.monotonic()
    meta = dict(series=args.series, repetition=repetition, group=group,
                payload_bytes=size, planned=rounds, warmup=warm, nodes=before["nodes"],
                revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                platform=platform.system() + " " + platform.release(), started=time.time(),
                network=args.environment, status="Failed", peers=args.peers)
    folder = Path("benchmarks/results") / str(time.time_ns())
    plan = None
    try:
        plan = cli("plan", size, args.node, args.address, rounds)["plan"]
        uid = plan["id"]
        folder = folder.with_name(uid)
        meta.update(run_id=uid, participants=plan["participants"])
        if len(plan["participants"]) != args.peers + 1 or set(group) != set(plan["participants"]):
            raise ValueError("unexpected participants")
        wait(uid, "Prepared")
        cli("start", uid)
        if args.series == "N5" or args.cancel:
            wait(uid, "Running")
            if args.cancel:
                time.sleep(3)
                stop = time.monotonic()
                cli("cancel", uid)
                wait(uid, "Cancelled")
                meta.update(status="Cancelled", cancel_ms=(time.monotonic()-stop)*1000)
            else:
                print("Wi-Fi bağlantısını şimdi kesin.", flush=True)
                wait(uid, "Failed")
                meta.update(status="InjectedFailure")
                print("Wi-Fi bağlantısını geri açın.", flush=True)
                lost = time.monotonic()
                while time.monotonic()-lost < 120:
                    if set(group) <= {n["id"] for n in cli("nodes")["nodes"] if n["state"] == "Ready"}:
                        meta.update(recovery_s=time.monotonic()-lost)
                        return
                    time.sleep(.5)
                raise TimeoutError("recovery")
            return
        result = wait(uid, "Completed")
        raw = Path(os.environ["WORKER_BENCH_DIR"]) / (uid + ".csv")
        with raw.open() as f:
            rows = list(csv.DictReader(f))
        if len(rows) != rounds or [int(r["elapsed_us"]) for r in rows] != result["elapsed_us"]:
            raise ValueError("trace mismatch")
        folder.mkdir(parents=True)
        with (folder / "samples.csv").open("w") as out:
            writer = csv.DictWriter(out, fieldnames=[*rows[0], "warmup", "run_id"])
            writer.writeheader()
            for i, row in enumerate(rows):
                writer.writerow(dict(row, warmup=int(i < warm), run_id=uid))
        meta["status"] = "Completed"
    except BaseException as exc:
        meta.update(error=str(exc), status="Timeout" if isinstance(exc, TimeoutError) else "Failed")
        if plan:
            subprocess.run([Path(os.environ.get("CARGO_TARGET_DIR","target")) / "debug/infer-cli",
                            "cancel", plan["id"]], timeout=5, capture_output=True)
        raise
    finally:
        meta["duration_s"] = time.monotonic()-start
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "environment.json").write_text(json.dumps(meta, indent=2))
        print(folder, meta["status"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series", choices=[f"N{i}" for i in range(6)])
    parser.add_argument("node")
    parser.add_argument("address")
    parser.add_argument("--peers", type=int, required=True)
    parser.add_argument("--environment", type=Path)
    parser.add_argument("--cancel", action="store_true")
    args = parser.parse_args()
    local = ipaddress.ip_address(args.address.rsplit(":", 1)[0].strip("[]")).is_loopback
    if local != (args.series == "N0") or args.peers not in {
            "N0": [1], "N1": [1], "N2": [2, 4], "N3": [1, 2, 4], "N4": [4], "N5": [4]}[args.series]:
        parser.error("wrong interface or number of peers")
    if args.cancel and args.series != "N3":
        parser.error("cancellation probe belongs to N3")
    if not local and not args.environment:
        parser.error("provide anonymized --environment JSON")
    args.environment = json.loads(args.environment.read_text()) if not local else {
        "interface": "lo", "radio": "NA (loopback)", "power": "NA (no Android device)",
        "traffic": "isolated Docker test, host background load uncontrolled"}
    group = sorted(n["id"] for n in cli("nodes")["nodes"] if n["state"] == "Ready")
    if args.node not in group or len(group) != args.peers + 1:
        parser.error("start only the planned workers")
    if args.series == "N4":
        start = time.monotonic()
        i = 0
        while time.monotonic()-start < 900:
            trial(args, 8192, 1000, 20, i, group)
            i += 1
    elif args.series == "N5" or args.cancel:
        trial(args, 16777216, 1000, 0, 1, group)
    else:
        for rep in range(1, 4):
            if args.series != "N3":
                trial(args, 8192, 1000, 20, rep, group)
            if args.series in ("N0", "N3"):
                trial(args, 16777216, 33, 3, rep, group)
