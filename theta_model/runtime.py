"""One long-lived process per stage. The parent owns the pins and temporary files."""

import hashlib
import importlib.util
import ipaddress
import json
import os
import secrets
import select
import shlex
import socket
import subprocess as sp
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

from .android import Application
from .gguf import check
from .plan import stage_files
from .tokens import Tokenizer


def read(proc, timeout=300):
    deadline = time.monotonic() + timeout
    while b"\n" not in proc.pending:
        if not select.select([proc.stdout], [], [], max(0, deadline - time.monotonic()))[0]:
            raise TimeoutError("Stage timed out")
        data = os.read(proc.stdout.fileno(), 65536)
        check(data, "Stage closed without a complete response")
        proc.pending += data
        check(len(proc.pending) < 1 << 20, "Oversized stage response")
    line, proc.pending = proc.pending.split(b"\n", 1)
    return json.loads(line)


def stop(proc):
    try:
        proc.stdin.close()
        proc.wait(timeout=3)
    except (OSError, sp.TimeoutExpired):
        proc.kill()
        proc.wait()
    proc.stdout.close()


def credentials(repo, root, n):
    if n == 1:
        return [""]
    path = repo / "benchmarks/collectives/run.py"
    src = importlib.util.spec_from_file_location("theta_credentials", path)
    mod = importlib.util.module_from_spec(src)
    src.loader.exec_module(mod)
    pins = mod.credentials(root, n)
    for name in ("key", "ca.key"):
        (root / name).unlink()
    return pins


class Group:
    def __init__(self, repo, binary, arm, model, args):
        self.repo, self.binary, self.arm, self.model, self.args = repo, binary, arm, model, args
        self.tokens = Tokenizer(model.meta)
        self.spec = model.spec(args.context)
        self.epoch = 0
        self.hub = str(ipaddress.IPv4Address(args.hub))
        self.n = 1 + len(args.android) if args.android else args.ranks
        check(
            not args.android
            or (
                args.ranks == 1
                and not ipaddress.ip_address(self.hub).is_loopback
                and len(set(args.android)) == len(args.android)
            ),
            "Use a LAN --hub and unique Android serials",
        )
        check(1 <= self.n <= min(4, self.spec["layers"]), "Invalid rank count")
        self.stack = ExitStack()
        self.jobs = []
        self.profiles = []
        self.ready = []
        self.valid = False

    def __enter__(self):
        try:
            self.setup()
            self.valid = True
            return self
        except BaseException:
            self.stack.close()
            raise

    def __exit__(self, *exc):
        self.stack.close()

    def setup(self):
        args = self.args
        root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        pins = credentials(self.repo, root, self.n)
        self.root = root
        devices = [None] + (args.android or [None] * (self.n - 1))
        names = args.backends.split(",")
        if len(names) == 1:
            names *= self.n
        check(
            len(names) == self.n
            and all(
                s in ["cpu", "cuda:0", "vulkan", "vulkan:0", "vulkan:1", "auto"] for s in names
            ),
            "Invalid backend list",
        )
        mem = [int(v) << 20 for v in args.memory.split(",")]
        if len(mem) == 1:
            mem *= self.n
        check(len(mem) == self.n and all(0 < v <= 1 << 40 for v in mem), "Invalid memory budgets")
        dirs = []
        apps = {}
        for i, serial in enumerate(devices):
            d = root
            if serial and args.apk:
                apps[i] = Application(serial)
                mem[i] = min(mem[i], apps[i].limit)
            elif serial:
                check(self.arm.is_file(), "Missing ARM64 stage")
                d = Path("/data/local/tmp/theta-" + secrets.token_hex(12))
                adb = ["adb", "-s", serial]
                sp.run(adb + ["shell", "mkdir", "-m", "700", str(d)], check=True, timeout=15)
                self.stack.callback(sp.run, adb + ["shell", "rm", "-r", str(d)], timeout=15)
                sp.run(
                    adb + ["push", self.arm, str(d / "stage")],
                    check=True,
                    timeout=180,
                    stdout=sp.DEVNULL,
                )
                sp.run(adb + ["shell", "chmod", "700", str(d / "stage")], check=True, timeout=15)
            dirs.append(d)
            cmd = self.command(serial, d, ["probe", names[i], str(self.spec["dim"])])
            probe = (
                apps[i].probe(names[i], self.spec["dim"])
                if i in apps
                else json.loads(sp.check_output(cmd, timeout=60))
            )
            gpu = not probe["backend"].startswith("cpu:")
            names[i] = probe["backend"].split()[0] if gpu else "cpu"
            # Estimate one layer in 256-row projections. No invented Wi-Fi rates.
            cost = probe["ns"] * max(1, (4 * self.spec["dim"] + 3 * self.spec["ffn"]) // 256)
            self.profiles.append(dict(gpu=gpu, ns=cost, network_ns=0, budget=mem[i]))
        if args.profile:
            overrides = json.loads(args.profile.read_text())
            check(len(overrides) == self.n, "Profile count mismatch")
            for p, entry in zip(self.profiles, overrides):
                for k in ("ns", "network_ns", "budget"):
                    if k in entry:
                        check(type(entry[k]) is int, "Expected integer profile cost")
                        p[k] = min(entry[k], p[k]) if k == "budget" else entry[k]
        self.plan = stage_files(self.model, self.spec, self.profiles, args.hybrid, root, pins)
        with socket.socket(type=socket.SOCK_DGRAM) as s:
            s.bind((self.hub, 0))
            self.plan["hub"] = f"{self.hub}:{s.getsockname()[1]}"
        raw = json.dumps(self.plan, separators=(",", ":"), allow_nan=False).encode()
        (root / "plan.json").write_bytes(raw)
        digest = hashlib.sha256(raw).hexdigest()
        for i, (serial, d) in enumerate(zip(devices, dirs)):
            if i in apps:
                apps[i].prepare(root, i)
                self.stack.callback(self.cleanup_pending, apps[i])
            elif serial:
                sp.run(
                    [
                        "adb",
                        "-s",
                        serial,
                        "push",
                        root / "plan.json",
                        root / f"{i}.bin",
                        root / f"{i}.pem",
                        str(d) + "/",
                    ],
                    stdout=sp.DEVNULL,
                    check=True,
                    timeout=600,
                )
        self.jobs = [None] * self.n
        for i in reversed(range(self.n)):
            serial, d = devices[i], dirs[i]
            if i in apps:
                apps[i].launch(i, digest, names[i], self.profiles[i]["budget"])
                continue
            cmd = self.command(
                serial,
                d,
                ["serve", str(d), str(i), digest, names[i], str(self.profiles[i]["budget"])],
            )
            proc = sp.Popen(cmd, stdin=sp.PIPE, stdout=sp.PIPE, bufsize=0)
            self.stack.callback(stop, proc)
            proc.pending = b""
            self.jobs[i] = proc
        self.ready = read(self.jobs[0])["stages"]
        check(len(self.ready) == self.n, "Incomplete group")
        for i, ready in enumerate(self.ready):
            check(ready.get("rank") == i and ready.get("ready"), "Rank unavailable")

    def cleanup_pending(self, app):
        if not self.ready:
            app.discard()

    def command(self, serial, d, params):
        if serial:
            return [
                "adb",
                "-s",
                serial,
                "shell",
                "-T",
                "exec " + shlex.join([str(d / "stage"), *params]),
            ]
        return [self.binary, *params]

    def generate(self, prompt, count):
        check(self.valid, "Restart the group after a failed request")
        start = time.monotonic()
        ids = self.tokens.encode(prompt)
        check(0 < count and len(ids) + count <= self.spec["context"], "Request exceeds context")
        self.epoch += 1
        frame = dict(epoch=self.epoch, input=ids, count=count, window=self.args.window)
        raw = json.dumps(frame, separators=(",", ":")).encode() + b"\n"
        self.valid = False
        data = memoryview(raw)
        while data:
            sent = self.jobs[0].stdin.write(data)
            check(sent, "Stage closed")
            data = data[sent:]
        times, output = [], []
        while True:
            event = read(self.jobs[0])
            if "token" not in event:
                break
            times.append(time.monotonic() - start)
            output.append(event["token"])
            check(len(output) <= count and 0 <= output[-1] < self.spec["vocab"], "Invalid token")
        profiles = event["stages"]
        check(len(profiles) == self.n, "Incomplete stage reports")
        for i, row in enumerate(profiles):
            check(
                row.pop("complete") == output and row["rank"] == i and row["epoch"] == self.epoch,
                "Stale stage or divergent output",
            )
        wall = time.monotonic() - start
        self.valid = True
        return dict(
            tokens=output,
            text=self.tokens.decode(output),
            input_ids=ids,
            ttft_s=times[0] if times else None,
            decode_tps=(len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else None,
            total_s=wall,
            tps=len(times) / wall,
            profile=profiles,
        )
