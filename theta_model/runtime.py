"""One long-lived process per stage. The parent owns the pins and temporary files."""

import hashlib
import importlib.util
import ipaddress
import itertools
import json
import math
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

from .android import Application, model_allocation, probe_result
from .gguf import check
from .plan import stage_files
from .tokens import Tokenizer
from .usb import usb_route


def stage_probe(cmd):
    return probe_result(sp.check_output(cmd, timeout=60))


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


def wireless_rtt(serial, hub):
    import re
    import statistics

    result = sp.run(
        [
            "adb",
            "-s",
            serial,
            "shell",
            "ping",
            "-c",
            "4",
            "-W",
            "1",
            str(ipaddress.IPv4Address(hub)),
        ],
        capture_output=True,
        text=True,
        timeout=10,
    )
    values = [float(v) for v in re.findall(r"time[=<]([0-9.]+) ms", result.stdout)]
    if not values:
        import sys

        print("Network RTT unavailable, using compute-only profile", file=sys.stderr)
        return 0
    return round(statistics.median(values) * 1e6)


class ThermalPolicy:
    """Use a single immutable window for every rank in one request."""

    def __init__(self, mode):
        check(mode in ("off", "observe", "auto"), "Unknown thermal policy")
        self.mode = mode
        self.supported = False
        self.limited = []
        self.previous = None

    def select(self, requested, hybrid):
        start = time.monotonic_ns()
        window = 1 if hybrid else requested
        if self.mode == "auto" and self.supported and self.limited:
            window = max(1, window // 2)
        changed = self.previous is not None and self.previous != window
        self.previous = window
        return window, dict(
            mode=self.mode,
            supported=self.supported,
            requested=requested,
            effective=window,
            limited_ranks=self.limited.copy(),
            changed=changed,
            decision_ns=time.monotonic_ns() - start,
        )

    @staticmethod
    def decode_quarters(stage_times):
        # The coordinator clock excludes UI delivery jitter and initial prefill.
        if len(stage_times) < 5 or None in stage_times:
            return None
        n = (len(stage_times) - 1) // 4
        first = stage_times[n] - stage_times[0]
        last = stage_times[-1] - stage_times[-1 - n]
        if min(first, last) <= 0:
            return None
        return dict(
            intervals=n,
            first_tps=n * 1e9 / first,
            last_tps=n * 1e9 / last,
            retained_pct=100 * first / last,
        )

    def update(self, profiles, decision):
        if self.mode == "off" or not self.supported:
            return
        limited = []
        for i, profile in enumerate(profiles):
            sample = profile.get("thermal")
            check(
                profile.get("effective_window") == decision["effective"]
                and isinstance(sample, dict) and type(sample.get("limited")) is bool,
                "Inconsistent thermal plan or missing rank report",
            )
            if sample["limited"]:
                limited.append(i)
        self.limited = limited
        decision["next_limited_ranks"] = limited.copy()


class Group:
    def __init__(self, repo, binary, arm, model, args):
        self.repo, self.binary, self.arm, self.model, self.args = repo, binary, arm, model, args
        self.tokens = Tokenizer(model.meta)
        self.spec = model.spec(args.context)
        self.epoch = 0
        self.thermal = ThermalPolicy(getattr(args, "thermal", "off"))
        self.hub = str(ipaddress.IPv4Address(args.hub))
        check(all(s.strip() for s in args.android), "Empty Android serial")
        self.mobile_only = getattr(args, "android_only", False)
        self.usb_peer = None
        if getattr(args, "usb_tether", False):
            check(len(args.android) == 1 and not self.mobile_only, "USB requires PC and one Android")
            host, self.usb_peer = usb_route(args.android[0])
            check(self.hub in ("127.0.0.1", host), "--hub conflicts with USB route")
            self.hub = host
        self.tensor = getattr(args, "tensor", False)
        check(
            not self.mobile_only or (args.android and not args.apk),
            "Android-only mode needs ADB and a shell rank on the first device",
        )
        self.n = (int(not self.mobile_only) + len(args.android)) if args.android else args.ranks
        check(
            not self.tensor or (self.n == 2 and not args.hybrid and not args.apk),
            "Tensor mode requires two matching standalone stages without hybrid",
        )
        check(
            not args.android
            or (
                args.ranks == 1
                and (self.n == 1 or not ipaddress.ip_address(self.hub).is_loopback)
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
        devices = (
            args.android if self.mobile_only else [None] + (args.android or [None] * (self.n - 1))
        )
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
            kind = self.model.tensors["blk.0.attn_q.weight"][1]
            if kind == 6:
                kind = 8
            # A fixed single-rank placement has no cuts to calibrate.
            fixed = self.n == 1 and names[i] != "auto" and not apps
            if fixed:
                gpu = names[i] != "cpu"
                cost = 1
            else:
                cmd = self.command(serial, d, ["probe", names[i], str(self.spec["dim"]), str(kind)])
                probe = (
                    apps[i].probe(names[i], self.spec["dim"], kind)
                    if i in apps
                    else stage_probe(cmd)
                )
                gpu = not probe["backend"].startswith("cpu:")
                names[i] = probe["backend"].split()[0] if gpu else "cpu"
                cost = probe["ns"] * max(1, (4 * self.spec["dim"] + 3 * self.spec["ffn"]) // 256)
            network = 0
            if serial and i and not args.profile and (not self.usb_peer or getattr(args, "tensor_sync", "") == "adaptive"):
                network = wireless_rtt(serial, self.hub)

            self.profiles.append(dict(gpu=gpu, ns=cost, network_ns=network, budget=mem[i]))
        if args.profile:
            overrides = getattr(args, "group_profile", None)
            if overrides is None:
                overrides = json.loads(args.profile.read_text())
            check(len(overrides) == self.n, "Profile count mismatch")
            for p, entry in zip(self.profiles, overrides):
                for k in ("ns", "network_ns", "budget"):
                    if k in entry:
                        check(type(entry[k]) is int, "Expected integer profile cost")
                        p[k] = min(entry[k], p[k]) if k == "budget" else entry[k]
        self.plan = stage_files(
            self.model,
            self.spec,
            self.profiles,
            args.hybrid,
            root,
            pins,
            self.tensor,
            getattr(args, "tensor_percent", None),
            getattr(args, "ffn_blocks", None),
            getattr(args, "vocab_shards", None),
            getattr(args, "reduce_block", None),
            getattr(args, "tensor_sync", "full"),
        )
        self.tensor = self.plan["tensor"]
        if self.usb_peer:
            self.plan["usb_peer"] = self.usb_peer
        activation = getattr(args, "activation", "fp32")
        check(activation in ("fp32", "auto", "fp16", "bf16", "int8"), "Invalid activation format")
        if activation != "fp32":
            check(self.n > 1 and not args.hybrid, "Compact activations require a pipeline or tensor group")
            self.plan["activation"] = activation
        if hasattr(args, "group_id"):
            # Bind even identical replicas to different manifest digests.
            self.plan["group_id"] = args.group_id
        self.plan["thermal"] = self.thermal.mode != "off"
        for i in apps:
            profile = self.profiles[i]
            profile["allocation"] = model_allocation(self.plan, i, profile["gpu"], profile["budget"])
        if self.mobile_only:
            self.plan["hub"] = f"{self.hub}:{secrets.randbelow(15000) + 49000}"
        else:
            with socket.socket(type=socket.SOCK_DGRAM) as s:
                s.bind((self.hub, 0))
                self.plan["hub"] = f"{self.hub}:{s.getsockname()[1]}"
        self.plan["direct"] = self.n >= 3 and not getattr(args, "relay", False)
        raw = json.dumps(self.plan, separators=(",", ":"), allow_nan=False).encode()
        (root / "plan.json").write_bytes(raw)
        digest = hashlib.sha256(raw).hexdigest()
        self.digest = digest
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
                        *([root / f"{i}.pem"] if self.n > 1 else []),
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
                apps[i].launch(
                    i, digest, names[i], self.profiles[i]["allocation"], self.plan["thermal"]
                )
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
        if self.usb_peer:
            check(all(s.get("usb_bound") for s in self.ready), "Update all USB workers")
        if activation != "fp32":
            check(all(s.get("activation") == activation for s in self.ready), "Update all activation workers")
        self.thermal.supported = all(s.get("thermal") == 1 for s in self.ready)
        self.scoped = all(stage.get("coord") == 1 for stage in self.ready)
        check(
            self.scoped or not (self.plan["vocab_shards"] or self.plan["reduce_block"]),
            "Update workers for vocabulary sharding or incremental reduction",
        )
        for i, ready in enumerate(self.ready):
            check(ready.get("tensor", False) == self.tensor, "Incompatible stage mode")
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

    def generate(self, prompt, count, batch=(), admit=None, complete=None):
        check(self.valid, "Restart the group after a failed request")
        start = time.monotonic()
        ids = self.tokens.encode(prompt)
        check(0 < count and len(ids) + count <= self.spec["context"], "Request exceeds context")
        check(
            len(batch) < 32
            and all(isinstance(p, str) and type(n) is int and n > 0 for p, n in batch),
            "Invalid batch",
        )
        extra = [dict(input=self.tokens.encode(p), count=n) for p, n in batch]
        check(
            len(ids) + count + sum(len(j["input"]) + j["count"] for j in extra)
            <= self.spec["context"],
            "Batch exceeds shared context",
        )
        if self.args.window == 4:
            check(
                not self.args.hybrid
                and all(
                    stage.get("paired") and stage.get("dag_window", 0) >= 4
                    for stage in self.ready
                )
                and (self.n <= 2 or all(stage.get("direct") for stage in self.ready)),
                "Window 4 requires updated DAG workers and a direct pipeline or tensor group",
            )
        speculate = getattr(self.args, "speculate", False)
        check(
            not speculate or (self.args.window in (2, 4) and not self.args.hybrid),
            "Speculation requires a two- or four-slot pipeline",
        )
        chunk = getattr(self.args, "prefill_chunk", None)
        check(
            chunk is None or (
                self.scoped and not speculate and not self.args.hybrid
                and self.args.window > 1 and 1 <= chunk <= self.args.window
            ),
            "Prefill chunk requires updated workers, window 2 or 4 and no hybrid or draft",
        )
        position = getattr(self.args, "trace_position", None)
        if position is not None:
            check(
                self.n <= 2
                and self.args.window == 1
                and not batch
                and not admit
                and not self.args.hybrid
                and 0 <= position < len(ids) + count - 1,
                "Trace requires one or two ranks, one sequence, window 1 and a valid zero-based position",
            )
        window, decision = self.thermal.select(self.args.window, self.args.hybrid)
        if window == 1:
            chunk, speculate = None, False
        elif chunk is not None:
            chunk = min(chunk, window)
        # Every rank must agree on the data/ACK boundary. Older stages and
        # non-resident peers keep the original one-window wire order.
        depth = 1
        if (
            self.n > 1 and window > 1 and not speculate
            and window == self.args.window and not self.tensor and not self.args.hybrid
            and self.scoped and all(
                stage.get("paired") and stage.get("pipeline_rows", 0) >= window
                and (self.n == 2 or stage.get("direct"))
                for stage in self.ready
            )
        ):
            depth = getattr(self.args, "pipeline_depth", 4)
            check(type(depth) is int and 1 <= depth <= 4, "Invalid pipeline depth")
        self.epoch += 1
        frame = dict(
            epoch=self.epoch,
            trace_position=position,
            input=ids,
            count=count,
            window=window,
            pipeline_depth=depth,
            scoped=self.scoped,
            prefill_chunk=chunk,
            paired=all(stage.get("paired", False) for stage in self.ready),
            batch=extra,
            speculate=speculate,
            live=admit is not None,
        )
        raw = json.dumps(frame, separators=(",", ":")).encode() + b"\n"
        self.valid = False
        data = memoryview(raw)
        while data:
            sent = self.jobs[0].stdin.write(data)
            check(sent, "Stage closed")
            data = data[sent:]
        times, output, stage_times = [], [], []
        others = [[] for _ in extra]
        finished = {}
        last_step = 0
        while True:
            event = read(self.jobs[0])
            if "candidates" in event:
                digest, epoch, key = event["scope"]
                step, seq, pos = key
                check(
                    self.plan["vocab_shards"] == "pc"
                    and digest == self.digest and epoch == self.epoch + 1
                    and step > last_step and 0 <= seq <= len(extra) and seq not in finished,
                    "Stale vocabulary decision",
                )
                prompt_size = len(ids) if seq == 0 else len(extra[seq - 1]["input"])
                generated = output if seq == 0 else others[seq - 1]
                check(pos == prompt_size + len(generated) - 1, "Wrong vocabulary position")
                last_step = step
                a, b = event["candidates"]
                vocab = self.spec["vocab"]
                check(
                    0 <= a[0] < vocab // 2 <= b[0] < vocab
                    and math.isfinite(a[1]) and math.isfinite(b[1]),
                    "Invalid vocabulary candidates",
                )
                winner = max((a, b), key=lambda pair: (pair[1], -pair[0]))[0]
                reply = dict(scope=event["scope"], winner=winner)
                self.jobs[0].stdin.write(json.dumps(reply).encode() + b"\n")
                continue
            if "finished" in event:
                seq = event["finished"]
                check(
                    admit is not None and self.scoped and event["epoch"] == self.epoch
                    and 0 <= seq <= len(extra) and seq not in finished,
                    "Invalid sequence completion",
                )
                tokens = output if seq == 0 else others[seq - 1]
                limit = count if seq == 0 else extra[seq - 1]["count"]
                check(
                    event["count"] == len(tokens) and (event["eos"] or len(tokens) == limit),
                    "Premature sequence completion",
                )
                digest = hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()
                check(event["receipt"] == digest, "Wrong sequence receipt")
                finished[seq] = digest
                if complete is not None:
                    complete(seq, dict(tokens=list(tokens), text=self.tokens.decode(tokens)))
                continue
            if "admit" in event:
                job = admit(event["admit"])
                if job is not None:
                    extra.append(job)
                    others.append([])
                data = memoryview(json.dumps(job, separators=(",", ":")).encode() + b"\n")
                while data:
                    sent = self.jobs[0].stdin.write(data)
                    check(sent, "Stage closed")
                    data = data[sent:]
                continue
            if "token" not in event:
                break
            seq = event.get("seq", 0)
            check(
                0 <= seq <= len(extra) and seq not in finished and 0 <= event["token"] < self.spec["vocab"],
                "Invalid sequence",
            )
            if seq:
                others[seq - 1].append(event["token"])
                check(len(others[seq - 1]) <= extra[seq - 1]["count"], "Excess output")
                continue
            times.append(time.monotonic() - start)
            stage_times.append(event.get("ns"))
            output.append(event["token"])
            check(len(output) <= count and 0 <= output[-1] < self.spec["vocab"], "Invalid token")
        if admit is not None and self.scoped:
            check(len(finished) == len(extra) + 1, "Missing sequence completion")
        expected = [finished[i] for i in range(len(finished))] if finished else [output, *others]
        profiles = event["stages"]
        check(len(profiles) == self.n, "Incomplete stage reports")
        for i, row in enumerate(profiles):
            if position is not None:
                check(row.get("trace", {}).get("position") == position, "Missing stage trace")
            check(
                row.pop("complete") == expected[0]
                and row.pop("batch", []) == expected[1:]
                and row["rank"] == i
                and row["epoch"] == self.epoch,
                "Stale stage or divergent output",
            )
        self.thermal.update(profiles, decision)
        if self.thermal.mode != "off":
            decision["decode_quarters"] = self.thermal.decode_quarters(stage_times)
        wall = time.monotonic() - start
        intervals = sorted(b - a for a, b in itertools.pairwise(times))
        self.valid = True
        return dict(
            stage_first_token_ns=stage_times[0] if stage_times else None,
            stage_decode_ns=(stage_times[-1] - stage_times[0])
            if len(stage_times) > 1 and None not in stage_times
            else None,
            interval_s={
                f"p{p}": intervals[(len(intervals) * p - 1) // 100] if intervals else None
                for p in (50, 95, 99)
            },
            tokens=output,
            text=self.tokens.decode(output),
            input_ids=ids,
            ttft_s=times[0] if times else None,
            decode_tps=(len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else None,
            total_s=wall,
            tps=len(times) / wall,
            profile=profiles,
            thermal=decision,
            batch=[dict(tokens=v, text=self.tokens.decode(v)) for v in others],
            aggregate_tps=(len(output) + sum(map(len, others))) / wall,
        )
