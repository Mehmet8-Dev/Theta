"""Run identical two-rank QUIC probes locally or via two ADB devices."""

import argparse
import ipaddress
import json
import os
import secrets
import subprocess as sp
import tempfile
from contextlib import ExitStack
from pathlib import Path

from theta_model.runtime import credentials

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--android", nargs=2)
    parser.add_argument("--hub", type=ipaddress.IPv4Address, default="127.0.0.1")
    parser.add_argument("--samples", type=int, default=10)
    args = parser.parse_args()
    if not 1 <= args.samples <= 100:
        parser.error("Expected 1–100 samples")
    if args.android and (
        args.hub.is_loopback or len(set(args.android)) != 2 or not all(args.android)
    ):
        parser.error("Use two different devices and the first device's LAN IP")
    dist = Path(os.getenv("CARGO_TARGET_DIR", ROOT / "target"))
    if args.android:
        dist /= "aarch64-linux-android"
    binary = dist / "release/examples/ahtp_net"
    hub = f"{args.hub}:{49000 + secrets.randbelow(15000)}"
    with ExitStack() as stack:
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        pins = credentials(ROOT, root, 2)
        commands = []
        for i, serial in enumerate(args.android or [None, None]):
            pem = root / f"{i}.pem"
            if serial:
                adb = ["adb", "-s", serial]
                d = "/data/local/tmp/theta-net-" + secrets.token_hex(12)
                sp.run(adb + ["shell", "mkdir", "-m", "700", d], check=True, timeout=15)
                stack.callback(sp.run, adb + ["shell", "rm", "-r", d], timeout=15)
                sp.run(
                    adb + ["push", binary, pem, d + "/"], check=True, timeout=60, stdout=sp.DEVNULL
                )
                sp.run(adb + ["shell", "chmod", "700", d + "/ahtp_net"], check=True, timeout=15)
                cmd = adb + ["shell", "-T", "exec", d + "/ahtp_net"]
                pem = d + "/" + pem.name
            else:
                cmd = [binary]
            commands.append(cmd + [str(i), hub, pem, *pins, str(args.samples)])
        logs = [stack.enter_context(tempfile.TemporaryFile()) for _ in commands]
        procs = []
        for cmd, log in zip(commands, logs):
            proc = stack.enter_context(sp.Popen(cmd, stdout=log))
            stack.callback(proc.kill)
            procs.append(proc)
        for proc in procs:
            if proc.wait(timeout=310):
                raise RuntimeError("QUIC probe failed")
        for log in logs:
            log.seek(0)
            for line in log:
                print(
                    json.dumps(
                        dict(route="android" if args.android else "loopback", **json.loads(line))
                    )
                )


if __name__ == "__main__":
    main()
