"""One long-lived process per stage. The parent owns the pins and temporary files."""

import hashlib
import importlib.util
import ipaddress
import itertools
import json
import math
import os
import platform
import secrets
import select
import shlex
import socket
import subprocess as sp
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

from .calibration import CostTable, identity
from .android import Application, model_allocation, probe_result
from .gguf import check
from .plan import stage_files
from .tokens import Tokenizer
from .usb import usb_graph, TetherRelay
from .recovery import Journal


def stage_probe(cmd):
    return probe_result(sp.check_output(cmd, timeout=60))


def read(proc, timeout=300):
    deadline = time.monotonic() + timeout
    while b"\n" not in proc.pending:
        if not select.select([proc.stdout], [], [], max(0, deadline - time.monotonic()))[0]:
            raise TimeoutError("Stage timed out")
        data = os.read(proc.stdout.fileno(), 65536)
        if not data:
            raise ConnectionError("Stage closed without a complete response")
        proc.pending += data
        check(len(proc.pending) < 1 << 20, "Oversized stage response")
    line, proc.pending = proc.pending.split(b"\n", 1)
    return json.loads(line)


def remove_remote(adb, directory):
    import warnings
    try:
        sp.run(adb + ["shell", "rm", "-r", str(directory)], check=True, timeout=15)
    except (OSError, sp.SubprocessError) as error:
        warnings.warn(f"Could not clean temporary stage directory {directory}: {error}")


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


def profile_entries(args):
    entries = json.loads(args.profile.read_text())
    indices = getattr(args, "group_indices", None)
    if not indices:
        return entries
    result = []
    for i in indices:
        entry = dict(entries[i])
        if "links" in entry:
            links = entry["links"]
            entry["links"] = {str(local): links[str(peer)] for local, peer in enumerate(indices)
                              if str(peer) in links}
        result.append(entry)
    return result


class Group:
    def __init__(self, repo, binary, arm, model, args):
        self.repo, self.binary, self.arm, self.model, self.args = repo, binary, arm, model, args
        self.tokens = Tokenizer(model.meta)
        self.spec = model.spec(args.context)
        self.cost_table = None
        self.identities = []
        self.epoch = 0
        self.handoff = getattr(args, "handoff", None)
        self.thermal = ThermalPolicy(getattr(args, "thermal", "off"))
        self.hub = str(ipaddress.IPv4Address(args.hub))
        from .c2_rank import C2Ranks
        from .mac_rank import MacRank
        mac = getattr(args, "mac", ())
        self.macs = [MacRank(host, args.mac_stage or "") for host in mac]
        c2_workers = getattr(args, "c2_worker", ())
        c2_data, c2_ssh = getattr(args, "c2_data", None), getattr(args, "c2_ssh", None)
        self.c2 = None
        if c2_workers:
            check(not (self.macs or args.android or args.apk or args.hybrid or args.ranks != 1
                       or getattr(args, "mac_stage", None) or getattr(args, "android_only", False)
                       or getattr(args, "usb_tether", False) or getattr(args, "groups", 1) != 1
                       or getattr(args, "cost_table", None) or getattr(args, "prepare_pair", None)
                       or getattr(args, "optimize", False) or args.profile),
                  "C2 requires fixed ranks and a local coordinator")
            check(c2_data is not None or not c2_ssh, "--c2-ssh requires --c2-data on that host")
            self.c2 = C2Ranks(c2_data or os.environ.get("C2_DATA_DIR", "var"), c2_ssh, c2_workers)
        else:
            check(not (c2_data or c2_ssh), "Specify --c2-worker with C2 options")
        self.remote_ranks = self.macs or c2_workers
        if self.macs:
            check(not (args.android or args.apk or getattr(args, "android_only", False)
                       or getattr(args, "usb_tether", False) or args.ranks != 1
                       or getattr(args, "groups", 1) != 1 or args.cost_table
                       or getattr(args, "prepare_pair", None)),
                  "Mac SSH rank groups currently require a fixed local coordinator and standalone stages")
            check(len({rank.host for rank in self.macs}) == len(self.macs)
                  and not ipaddress.ip_address(self.hub).is_loopback,
                  "Use a reachable --hub IPv4 address and distinct Mac SSH hosts")
            if getattr(args,"optimize",False):
                check(args.profile or getattr(args,"pin_workers",None),
                      "Mac automatic placement needs a cost profile or pinned ranks")
        self.mac_ips = [ipaddress.IPv4Address(ip) for ip in getattr(args,"mac_ip",())]
        if self.mac_ips or self.c2:
            check(len(self.mac_ips) == len(self.remote_ranks)
                  and len({*self.mac_ips, ipaddress.IPv4Address(self.hub)}) == len(self.mac_ips) + 1
                  and not any(ip.is_loopback or ip.is_multicast or ip.is_unspecified
                              for ip in [*self.mac_ips, ipaddress.IPv4Address(self.hub)]),
                  "Specify distinct, non-loopback --hub and --mac-ip IPv4 addresses for each remote rank")
        self.mac_ring = getattr(args, "mac_topology", "star") == "ring"
        if self.mac_ring:
            check(len(self.mac_ips) >= 2 and not getattr(args, "relay", False)
                  and not args.hybrid and not args.tensor,
                  "Mac TCP ring requires two or three explicitly addressed remote workers and pipeline placement")
        self.ane_bundle = getattr(args, "ane_bundle", None)
        self.ane_tensor_bundles = getattr(args, "ane_tensor_bundles", None)
        self.ane_mode = getattr(args, "ane", None)
        self.metal4_ml_bundle = getattr(args, "metal4_ml_bundle", None)
        if self.metal4_ml_bundle:
            check(platform.system() == "Darwin" and platform.machine() == "arm64"
                  and args.backends in ("metal", "metal:0")
                  and not (self.remote_ranks or args.android or args.tensor or args.hybrid or args.ranks != 1
                           or getattr(args, "groups", 1) != 1 or getattr(args, "prepare_pair", None)
                           or getattr(args, "optimize", False)
                           or self.ane_bundle or self.ane_mode in ("auto", "required")),
                  "Metal 4 ML requires one Apple Silicon Metal rank and exclusive FFN selection")
            from .ane_bundle import validate_metal4_bundle
            validate_metal4_bundle(self.metal4_ml_bundle)
        self.ane_reason = "disabled"
        if self.ane_mode == "off":
            self.ane_bundle = None
        elif self.ane_bundle or self.ane_mode in ("auto", "required"):
            try:
                check(platform.system() == "Darwin" and platform.machine() == "arm64"
                      and not (self.remote_ranks or args.android or args.tensor or args.hybrid or args.ranks != 1
                               or getattr(args,"groups",1) != 1 or getattr(args,"prepare_pair",None)
                               or getattr(args,"optimize",False))
                      and args.backends in ("metal","metal:0"),
                      "ANE bundles require one local Apple Silicon Metal stage")
                if self.ane_mode:
                    from .ane_bundle import accepted_bundle
                    accepted_bundle(self.ane_bundle, getattr(args, "ane_evidence", None))
                self.ane_reason = "accepted_evidence" if self.ane_mode else "compute_plan_only"
            except (ValueError, OSError, KeyError, TypeError) as error:
                if self.ane_mode != "auto":
                    raise
                self.ane_bundle = None
                self.ane_reason = str(error)
        self.rdma_direct = getattr(args, "rdma_direct", False)
        self.sequence_parallel = getattr(args, "sequence_parallel", False)
        self.sequence_dma = self.rdma_direct and self.sequence_parallel
        self.rdma_ports = list(getattr(args,"rdma_port",()))
        rdma_edges = getattr(args, "rdma_edge", ())
        self.rdma_edges = []
        if getattr(args,"transport","auto") == "tb-rdma":
            import re
            from .apple import cable_edges

            check(platform.system() == "Darwin" and platform.machine() == "arm64"
                  and 1 <= len(self.remote_ranks) == len(self.mac_ips) <= 3
                  and getattr(args,"activation","fp32") == ("int8" if self.sequence_dma else "fp32")
                  and not args.hybrid,
                  "tb-rdma requires Apple Silicon and explicit --mac-ip for each worker. Use INT8 for direct sequence TP and FP32 otherwise")
            if len(self.remote_ranks) == 1:
                check(not rdma_edges and len(self.rdma_ports) == 2
                      and all(re.fullmatch(r"rdma_en[0-9]+", p) for p in self.rdma_ports)
                      and not getattr(args, "optimize", False),
                      "Two-rank RDMA requires fixed ranks and two --rdma-port values")
            else:
                ranks = 1 + len(self.remote_ranks)
                pinned = getattr(args, "pin_workers", None) == tuple(range(ranks))
                optimize = getattr(args, "optimize", False)
                ffn_star = args.tensor and args.tensor_sync == "ffn" and optimize and pinned
                pipeline = not args.tensor and (not optimize or pinned)
                check(not self.rdma_ports and (ffn_star or pipeline),
                      "Multi-rank RDMA needs a fixed pipeline or an FFN star with all workers pinned")
                self.rdma_edges = cable_edges(rdma_edges, ranks, ring=self.mac_ring)
        else:
            check(not (self.rdma_ports or rdma_edges),
                  "--rdma-port and --rdma-edge require explicit --transport tb-rdma")
            check(not getattr(args,"rdma_tcp_recovery",False),
                  "--rdma-tcp-recovery requires explicit --transport tb-rdma")
        if self.rdma_direct:
            check(self.rdma_ports and not args.hybrid
                  and (self.sequence_dma or (not args.tensor and args.window == 1))
                  and not getattr(args,"also",()) and not getattr(args,"speculate",False)
                  and getattr(args,"trace_position",None) is None
                  and all(backend in ("metal","metal:0") for backend in args.backends.split(",")),
                  "--rdma-direct requires explicit Metal backends and one sequence. Pipeline mode uses window 1")
        check(all(s.strip() for s in args.android), "Empty Android serial")
        self.mobile_only = getattr(args, "android_only", False)
        self.usb_paths = {}
        self.bridge = self.mobile_only and getattr(args,"relay",False) and getattr(args,"usb_tether",False)
        if getattr(args, "usb_tether", False):
            serials = [s for s in args.android if s not in getattr(args, "offline", ())]
            self.usb_paths = usb_graph(serials, self.mobile_only and not self.bridge) if serials else {}
            check(serials or getattr(args,"offline",()), "USB requires at least one Android peer")
            host = next(iter(self.usb_paths.values()), (self.hub,None))[0]
            check(self.hub in ("127.0.0.1", host), "--hub conflicts with USB route")
            self.hub = host
        self.usb_peer = bool(self.usb_paths)
        self.tensor = getattr(args, "tensor", False)
        if getattr(args, "tensor_sync", "") == "head":
            check(getattr(args, "activation", "fp32") == "fp32" and not getattr(args, "speculate", False),
                  "Head mode requires FP32 transfer and no speculation")
        check(
            not self.mobile_only or (args.android and (not args.apk or self.usb_peer)),
            "Android-only mode needs ADB and a shell rank on the first device",
        )
        self.n = 1 + len(self.remote_ranks) if self.remote_ranks else (
            (int(not self.mobile_only) + len(args.android)) if args.android else args.ranks
        )
        check(
            not self.tensor or ((self.n == 2 or (self.n>2 and getattr(args,"optimize",False))) and not args.hybrid and not args.apk),
            "Tensor mode requires two matching standalone stages without hybrid",
        )
        check(
            not args.android
            or (
                args.ranks == 1
                and (self.n == 1 or getattr(args,"offline",()) or not ipaddress.ip_address(self.hub).is_loopback)
                and len(set(args.android)) == len(args.android)
            ),
            "Use a LAN --hub and unique Android serials",
        )
        check(1 <= self.n <= min(4, self.spec["layers"]), "Invalid rank count")
        self.collective = getattr(args, "collective", "direct")
        check(self.collective == "direct" or (
            self.tensor and args.window == 1 and not self.usb_peer
            and not (self.rdma_ports or self.rdma_edges)
            and (self.collective == "ring" or getattr(args, "activation", "fp32") == "fp32")
            and getattr(args, "reduce_block", None) is None
        ), "Alternate collectives require TCP, tensor placement and window 1. Only ring supports compact encoding")
        check(not self.sequence_parallel or (
            self.n == 2 and self.tensor and args.tensor_sync == "full"
            and args.window in (2, 4)
            and self.collective == "direct" and (self.sequence_dma or not (self.rdma_ports or self.rdma_edges))
            and (not self.sequence_dma or getattr(args, "reduce_block", None) is None)
            and not getattr(args, "optimize", False) and args.op in ("run", "serve")
            and not getattr(args, "speculate", False) and not getattr(args, "continuous", False)
            and getattr(args, "trace_position", None) is None
            and getattr(args, "profile_position", None) is None
        ), "Sequence parallel prefill requires TP2, --tensor-sync full and window 2 or 4")
        if self.ane_tensor_bundles:
            check(platform.system() == "Darwin" and platform.machine() == "arm64"
                  and self.sequence_parallel and not self.remote_ranks and not args.android
                  and getattr(args, "groups", 1) == 1 and len(self.ane_tensor_bundles) == 2
                  and set(args.backends.split(",")) <= {"metal", "metal:0"}
                  and not (self.ane_bundle or self.ane_mode or self.metal4_ml_bundle),
                  "Rank-specific Core ML bundles require local Apple Silicon Metal TP2 sequence parallelism")
            self.ane_reason = "compute_plan_only"
        self.prefix_cache = getattr(args, "prefix_cache", False)
        check(not self.prefix_cache or (
            self.n == 1 and not self.remote_ranks and not args.android
            and not self.tensor and not args.hybrid and args.backends == "cpu"
            and not getattr(args, "optimize", False) and getattr(args, "groups", 1) == 1
            and getattr(args, "op", "run") == "run"
            and getattr(args, "trace_position", None) is None
            and getattr(args, "profile_position", None) is None
        ), "Prefix cache requires a private, untraced standalone CPU run")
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
        from .apple import _run as apple_command, rdma_status, tcp_route

        args = self.args
        root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.placement = None
        self.root = root
        devices = (
            args.android if self.mobile_only else [None] + list(self.remote_ranks or args.android or [None] * (self.n - 1))
        )
        names = args.backends.split(",")
        if len(names) == 1:
            names *= self.n
        check(
            len(names) == self.n
            and all(
                s in ["cpu", "cuda:0", "vulkan", "vulkan:0", "vulkan:1", "metal", "metal:0", "auto"] for s in names
            ),
            "Invalid backend list",
        )
        mem = [int(v) << 20 for v in args.memory.split(",")]
        if len(mem) == 1:
            mem *= self.n
        check(len(mem) == self.n and all(0 < v <= 1 << 40 for v in mem), "Invalid memory budgets")
        if self.rdma_ports or self.rdma_edges:
            endpoints = list(enumerate(self.rdma_ports)) or [end for cable in self.rdma_edges for end in cable]
            probes = [apple_command, *(mac.probe for mac in self.macs)]
            # C2 leaves check their own assigned ports during authenticated preparation.
            reports = [(i, port, rdma_status(port, probes[i])) for i, port in endpoints
                       if not self.c2 or i == 0]
            check(all(reason == "port_active" for _, _, reason in reports),
                  "Thunderbolt RDMA unavailable: " + ", ".join(
                      f"rank {i} {port}={reason}" for i, port, reason in reports))
        if getattr(args, "cost_table", None):
            check(not args.profile, "Choose either measured costs or a manual profile")
            target = args.cost_context if args.cost_context is not None else self.spec["context"]
            check(1 <= target <= self.spec["context"], "Cost context exceeds allocation")
            self.cost_table = CostTable(args.cost_table)
            self.stack.callback(self.cost_table.close)
        overrides = None
        if args.profile:
            overrides = profile_entries(args)
            check(len(overrides) == self.n, "Profile count mismatch")
        kernels = {}
        dirs = []
        apps = {}
        c2_inventory = self.c2.inventory(rdma=bool(self.rdma_ports or self.rdma_edges)) if self.c2 else None
        for i, serial in enumerate(devices):
            c2_leaf = self.c2 is not None and i > 0
            d = root
            if getattr(args, "optimize", False) and ((overrides and overrides[i].get("unavailable")) or serial in getattr(args,"offline",())):
                dirs.append(d)
                if self.cost_table is not None:
                    self.identities.append(None)
                self.profiles.append(dict(gpu=False, ns=1, network_ns=0, budget=mem[i],
                                          capacity=mem[i], unavailable=True,
                                          disconnected=serial in getattr(args,"offline",())))
                continue
            if c2_leaf:
                node = c2_inventory[serial]
                mem[i] = min(mem[i], node["usable_bytes"])
                check(mem[i] > 0, f"C2 worker {serial} has no usable budget")
                names[i] = self.c2.backend(node, names[i])
            elif serial in self.macs:
                d = serial.prepare(self.stack)
            elif serial and args.apk and not (self.mobile_only and i == 0):
                apps[i] = Application(serial)
                mem[i] = min(mem[i], apps[i].limit)
            elif serial:
                check(self.arm.is_file(), "Missing ARM64 stage")
                d = Path("/data/local/tmp/theta-" + secrets.token_hex(12))
                adb = ["adb", "-s", serial]
                sp.run(adb + ["shell", "mkdir", "-m", "700", str(d)], check=True, timeout=15)
                self.stack.callback(remove_remote, adb, d)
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
            apple_local = (platform.system() == "Darwin" and platform.machine() == "arm64"
                           and not args.android and self.n == 1)
            working_set = None
            if self.handoff or self.sequence_parallel:
                gpu = names[i] != "cpu"
                if self.sequence_parallel and gpu:
                    probe = stage_probe(self.command(serial, d, ["identity", names[i]]))
                    names[i] = probe["backend"].split()[0]
                    working_set = probe.get("recommended_working_set_bytes")
                    gpu = not names[i].startswith("cpu:")
                    names[i] = names[i] if gpu else "cpu"
                cost = 1
            elif c2_leaf:
                gpu = names[i] != "cpu"
                cost = 1
            elif self.remote_ranks or (apple_local and names[i] == "auto"):
                # Do not invoke the timing probe for Apple group admission.
                probe = stage_probe(self.command(serial, d, ["identity", names[i]]))
                if self.rdma_ports or self.rdma_edges:
                    check(probe.get("thunderbolt_compiled") is True,
                          f"Rank {i} stage was built without Apple Thunderbolt Verbs")
                names[i] = probe["backend"].split()[0]
                working_set = probe.get("recommended_working_set_bytes")
                gpu = not names[i].startswith("cpu:")
                names[i] = names[i] if gpu else "cpu"
                cost = 1
            elif fixed:
                if self.cost_table is not None:
                    probe = stage_probe(self.command(serial, d, ["identity", names[i]]))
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
            # Conservative planning defaults, never reported as measured RTT.
            network = 500_000 if self.usb_peer and i else 0
            if serial and not self.remote_ranks and i and not args.profile and not self.usb_peer:
                network = wireless_rtt(serial, self.hub)

            profile = dict(gpu=gpu, ns=cost, network_ns=network, budget=mem[i], capacity=mem[i])
            if working_set:
                profile["recommended_working_set_bytes"] = working_set
            if self.mac_ips:
                profile["route"] = ["c2-tcp" if self.c2 else "mac-tcp", self.hub,
                                    self.hub if i == 0 else str(self.mac_ips[i-1])]
                if i and not self.c2:
                    profile["tcp_route"] = tcp_route(self.hub, serial.probe)
                    if self.mac_ring:
                        profile["tcp_ring_routes"] = {
                            str(ip): tcp_route(str(ip), serial.probe)
                            for j, ip in enumerate(self.mac_ips, 1)
                            if i != j
                        }
                elif i == 0 and platform.system() == "Darwin":
                    profile["tcp_routes"] = [tcp_route(str(ip), apple_command) for ip in self.mac_ips]
            if self.rdma_ports:
                profile["rdma_port"] = self.rdma_ports[i]
                profile["route"] += [self.rdma_ports[i]]
            if self.rdma_edges:
                profile["rdma_ports"] = {str(peer): port
                    for ends in self.rdma_edges for (rank, port), (peer, _) in (ends, ends[::-1])
                    if rank == i}
                profile["route"] += [profile["rdma_ports"]]
            if self.usb_paths:
                profile["bytes_per_s"] = 40_000_000
                profile["usb_host"] = serial is None
                profile["usb_bridge"] = self.bridge
                profile["route"] = list(self.usb_paths.get(serial, ("hub",self.hub)))
            if self.cost_table is not None:
                check(probe.get("driver"), "Update stage for device calibration")
                binary = self.arm if serial else self.binary
                if i in apps:
                    binary = apps[i].binary, i
                    kernels[binary] = apps[i].stage_digest()
                if binary not in kernels:
                    with binary.open("rb") as source:
                        kernels[binary] = hashlib.file_digest(source, "sha256").hexdigest()
                key = identity(self.model, self.spec, serial, probe["backend"], probe["driver"], kernels[binary])
                self.identities.append(key)
                profile.update(self.cost_table.lookup(key, self.spec, args.cost_phase, target, args.cost_rows))
            self.profiles.append(profile)
        self.inventory_keys = list(self.identities)
        self.base_profiles = [dict(p) for p in self.profiles]
        if overrides is not None:
            for p, entry in zip(self.profiles, overrides):
                if p.get("unavailable"):
                    continue
                if getattr(args,"optimize",False):
                    for k in ("links","route","bytes_per_s","reserve_bytes","embedding_ns","selection_ns","logits_ns","unavailable","migration_ns"):
                        if k in entry and not (k=="route" and (self.usb_paths or self.mac_ips)):
                            p[k]=entry[k]
                if self.collective == "auto":
                    if "links" in entry:
                        p["links"] = entry["links"]
                    if "route" in entry and not (self.usb_paths or self.mac_ips):
                        p["route"] = entry["route"]
                for k in ("ns", "network_ns", "budget"):
                    if k in entry:
                        check(type(entry[k]) is int, "Expected integer profile cost")
                        p[k] = min(entry[k], p[k]) if k == "budget" else entry[k]
        choice = None
        if getattr(args,"optimize",False):
            from .placement import choose
            self.inventory = self.profiles
            decision_profiles = getattr(args,"proposed_profiles",self.inventory)
            for current, proposed in zip(self.inventory,decision_profiles,strict=True):
                check(current.get("unavailable") == proposed.get("unavailable") and
                      (current.get("unavailable") or (current["gpu"] == proposed["gpu"] and current["budget"] >= proposed["budget"])),
                      "Worker capabilities changed during admission")
            self.placement = choose(self.model,self.spec,decision_profiles,args)
            choice = self.placement["selected"]
            expected = getattr(args,"expected_plan",None)
            check(expected is None or expected == choice["id"], "Placement changed during preparation")
            indices = choice["workers"]
            self.n = len(indices)
            self.profiles = [self.inventory[i] for i in indices]
            devices = [devices[i] for i in indices]
            dirs = [dirs[i] for i in indices]
            names = [names[i] for i in indices]
            if self.identities:
                self.identities = [self.identities[i] for i in indices]
            apps = {rank:apps[i] for rank,i in enumerate(indices) if i in apps}
            self.mobile_only = devices[0] is not None
            check(not self.mobile_only or all(devices), "The PC must be first when it participates in compute")
            if self.n==1:
                self.usb_peer=None
            self.tensor=choice["layout"] is not None
        pins = credentials(self.repo, root, self.n)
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
            getattr(args, "tensor_sync", "full") if not choice else "full",
            placement=choice,
        )
        self.devices = devices
        if self.handoff:
            self.plan["handoff"] = self.handoff
        if self.prefix_cache:
            self.plan["prefix_cache"] = True
        self.plan["generation"] = getattr(args,"generation",1)
        if self.mac_ips and self.n > 1:
            addresses = dict(zip(self.remote_ranks, self.mac_ips, strict=True))
            self.plan["mac_ips"] = [str(addresses[rank]) for rank in devices[1:]]
        if self.rdma_ports:
            self.plan["rdma_ports"] = self.rdma_ports
            self.plan["rdma_direct"] = self.rdma_direct
        if self.rdma_edges:
            self.plan["rdma_edges"] = self.rdma_edges
        if self.ane_bundle:
            self.plan["ane_bundle"] = str(self.ane_bundle.resolve())
        if self.ane_tensor_bundles:
            self.plan["ane_tensor_bundles"] = [str(bundle.resolve()) for bundle in self.ane_tensor_bundles]
            self.plan["ane_auto"] = self.ane_mode == "auto"
        if self.metal4_ml_bundle:
            self.plan["metal4_ml_bundle"] = str(self.metal4_ml_bundle.resolve())
        self.tensor = self.plan["tensor"]
        if self.sequence_parallel:
            self.plan["sequence_parallel"] = True
        collective_estimates = None
        if self.collective == "auto":
            from .collective import select
            rank_profiles = self.profiles
            if choice is not None:
                rank_profiles = [
                    dict(p, links={str(rank): p["links"][str(index)]
                         for rank, index in enumerate(indices) if str(index) in p.get("links", {})})
                    for p in self.profiles
                ]
            if self.tensor and self.n > 1:
                self.collective, collective_estimates = select(rank_profiles, self.spec["dim"])
            else:
                self.collective = "direct"
        if self.collective != "direct":
            check(self.tensor and self.n >= 2, "Alternate collectives need a multi-rank tensor plan")
            self.plan["collective"] = self.collective
        if self.usb_peer:
            paths = [self.usb_paths[serial] for serial in devices[1:]]
            self.bridge = self.bridge or (self.mobile_only and devices[0] in self.usb_paths)
            if self.bridge:
                self.plan["usb_bridge"] = self.usb_paths[devices[0]]
                self.hub = self.plan["usb_bridge"][1]
            else:
                self.hub = paths[0][0]
            self.plan["usb_paths"] = paths
        activation = getattr(args, "activation", "fp32")
        check(activation in ("fp32", "auto", "fp16", "bf16", "int8", "int4", "q4"), "Invalid activation format")
        if choice is not None:
            self.plan["placement_id"]=choice["id"]
            if self.tensor:
                cut = choice["layout"]["kv_cut"]
                kv = self.spec["kv"]
                self.plan["layer_placement"] = [
                    dict(kv=[cut,kv-cut] if cut else [kv]*self.n,
                         ffn=([b-a for a,b in itertools.pairwise(choice["layout"]["ffn_spans"])]
                              if "ffn_spans" in choice["layout"] else [width,self.spec["ffn"]-width]),
                         reductions=2 if cut else 1)
                    for width in choice["layout"]["ffn_cuts"]
                ]
            if self.n==1:
                activation="fp32"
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
            with socket.socket(type=socket.SOCK_STREAM) as s:
                s.bind((self.hub, 0))
                self.plan["hub"] = f"{self.hub}:{s.getsockname()[1]}"
        if self.plan.get("usb_bridge"):
            port = int(self.plan["hub"].rsplit(":",1)[1])
            for path in self.plan["usb_paths"]:
                relay = TetherRelay(path,self.plan["usb_bridge"],port)
                self.stack.callback(relay.close)
        self.plan["direct"] = (self.n >= 3 and not self.tensor and not self.usb_peer
                               and (not self.remote_ranks or self.mac_ring)
                               and not getattr(args,"relay",False))
        if self.remote_ranks:
            self.plan["tcp_topology"] = ("local" if self.n == 1 else "ring"
                                         if self.plan["direct"] else "star")
            if not (self.plan["direct"] or self.tensor):
                self.plan["pipeline_relays"] = [[rank, 0, rank + 1] for rank in range(1, self.n - 1)]
        raw = json.dumps(self.plan, separators=(",", ":"), allow_nan=False).encode()
        (root / "plan.json").write_bytes(raw)
        digest = hashlib.sha256(raw).hexdigest()
        self.digest = digest
        if self.c2:
            if self.rdma_ports or self.rdma_edges:
                sp.run([self.binary, "admit-rdma", str(root), "0", digest],
                       check=True, timeout=20)
            self.c2.stage(self.stack, root, digest, names, self.profiles)
        else:
            for i, (serial, d) in enumerate(zip(devices, dirs)):
                if serial in self.macs:
                    serial.upload(d, [root / "plan.json", root / f"{i}.bin", root / f"{i}.pem"])
                elif i in apps:
                    apps[i].prepare(root, i)
                    self.stack.callback(self.cleanup_pending, apps[i])
                elif serial:
                    sp.run(
                        [
                            "adb", "-s", serial, "push", root / "plan.json", root / f"{i}.bin",
                            *([root / f"{i}.pem"] if self.n > 1 else []), str(d) + "/",
                        ],
                        stdout=sp.DEVNULL,
                        check=True,
                        timeout=600,
                    )
        self.jobs = [None] * self.n
        # Close the hub stdin before waiting for leaves to finish the protocol.
        for i in reversed(range(self.n)):
            serial, d = devices[i], dirs[i]
            if self.c2 and i > 0:
                continue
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
        if self.handoff:
            check(all(stage.get("kv_handoff") is True for stage in self.ready),
                  "All phase ranks must acknowledge KV handoff")
        if self.sequence_parallel:
            check(all(stage.get("sequence_parallel") is True for stage in self.ready),
                  "Every tensor rank must acknowledge sequence prefill")
        if self.prefix_cache:
            check(self.ready[0].get("prefix_cache") is True,
                  "The stage must acknowledge the private prefix cache")
        if self.ane_mode != "auto" and self.ane_bundle:
            check(self.ready[0].get("ane_plan_admitted"),
                  "Core ML plan was not admitted")
        if self.ane_tensor_bundles:
            check(all(stage.get("ane_plan_admitted") for stage in self.ready),
                  "Both tensor ranks must admit their Core ML FFN bundles")
        if self.metal4_ml_bundle:
            check(self.ready[0].get("metal4_ml_admitted"), "Metal 4 ML plan was not admitted")
        self.ready[0]["ane_selection"] = self.ane_reason
        if self.rdma_ports or self.rdma_edges:
            expected = ("tb-rdma-sequence" if self.sequence_dma else
                        "tb-rdma-direct" if self.rdma_direct else "tb-rdma-staged")
            check(all(s.get("data_transport") == expected for s in self.ready),
                  "Each rank must acknowledge its Thunderbolt data lane")
        if self.remote_ranks:
            for stage in self.ready:
                stage["tcp_topology"] = self.plan["tcp_topology"]
            if self.plan.get("pipeline_relays"):
                self.ready[0]["pipeline_relays"] = self.plan["pipeline_relays"]
        if self.collective != "direct":
            expected = "ring" if self.collective == "recursive" and self.n == 3 else self.collective
            check(all(stage.get("collective") == expected for stage in self.ready),
                  "Each rank must acknowledge the configured collective")
        if collective_estimates is not None:
            self.ready[0]["collective_estimates_ns"] = collective_estimates
        if self.c2:
            self.ready[0]["c2_run"] = self.c2.run_id
            for i, worker in enumerate(self.c2.workers, 1):
                self.ready[i]["c2_worker"] = worker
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
            if self.cost_table is not None:
                key = self.identities[i]
                check(ready["ready"] == key["backend"] and ready.get("driver") == key["driver"],
                      "Calibration device changed after placement")
            if choice is not None or self.c2 or self.handoff:
                check(ready.get("manifest") == self.digest and ready.get("weights") == self.plan["hashes"][i],
                      "Worker did not acknowledge the prepared manifest and weights")
            check(ready.get("tensor", False) == self.tensor, "Incompatible stage mode")
            check(ready.get("rank") == i and ready.get("ready"), "Rank unavailable")

    def cleanup_pending(self, app):
        if not self.ready:
            app.discard()

    def command(self, serial, d, params):
        if serial in self.macs:
            return serial.command(serial.stage, *params)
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

    def generate(self, prompt, count, batch=(), admit=None, complete=None, *, replay_ids=None, handoff=None):
        check(self.valid, "Restart the group after a failed request")
        check(not self.sequence_parallel or (not batch and admit is None),
              "Sequence parallel prefill accepts one sequence per request")
        check(not self.prefix_cache or (admit is None and complete is None),
              "Prefix cache is limited to private batch requests")
        check(not self.rdma_direct or (not batch and admit is None and complete is None),
              "direct RDMA currently accepts one sequence")
        start = time.monotonic()
        ids = self.tokens.encode(prompt) if replay_ids is None else replay_ids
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
        capture = getattr(self.args, "profile_position", None)
        if capture is not None:
            check(position is None and not speculate and not admit and 0 <= capture < len(ids)+count-1,
                  "Profile one valid primary position without serial trace, speculation or live admission")
            check(all(r.get("profile_version") == 1 for r in self.ready), "Update operator profiling workers")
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
        requested = 1 if self.plan.get("head_cut") else self.args.window
        window, decision = self.thermal.select(requested, self.args.hybrid)
        if window == 1:
            chunk, speculate = None, False
        elif chunk is not None:
            chunk = min(chunk, window)
        check(not self.sequence_dma or (window > 1 and chunk != 1 and len(ids) > 1),
              "Sequence DMA requires a prefill window with at least two prompt tokens")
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
            depth = getattr(self.args, "pipeline_depth", None)
            if depth is None:
                # Give each decoder window a pair of rows to reuse K blocks.
                # Preserve explicit depth, continuous admission and other plans.
                depth = 4
                if (getattr(self.args, "tensor_sync", "") in ("layers", "adaptive")
                        and not admit and extra and all(p["gpu"] for p in self.profiles)):
                    depth = min(4, (len(extra) + 2) // 2)
                    if chunk is None:
                        chunk = 1
            check(type(depth) is int and 1 <= depth <= 4, "Invalid pipeline depth")
        self.epoch += 1
        frame = dict(
            epoch=self.epoch,
            trace_position=position,
            profile_position=capture,
            input=ids,
            count=count,
            window=window,
            pipeline_depth=depth,
            scoped=self.scoped,
            window_ack=(
                self.n >= 2 and window > 1 and self.scoped and not speculate
                and position is None and not self.tensor and not self.args.hybrid
                and all(s.get("window_ack") for s in self.ready)
            ),
            prefill_chunk=chunk,
            paired=all(stage.get("paired", False) for stage in self.ready),
            batch=extra,
            speculate=speculate,
            live=admit is not None,
        )
        if handoff is not None:
            check(self.handoff is not None, "KV handoff requires a private phase group")
            frame["handoff"] = handoff
        raw = json.dumps(frame, separators=(",", ":")).encode() + b"\n"
        self.journal = Journal(ids, count, extra)
        self.valid = False
        data = memoryview(raw)
        while data:
            sent = self.jobs[0].stdin.write(data)
            if not sent:
                raise ConnectionError("Stage closed")
            data = data[sent:]
        times, stage_times = [], []
        output = self.journal.rows[0].confirmed
        others = [row.confirmed for row in self.journal.rows[1:]]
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
                self.journal.rows[seq].finished = True
                if complete is not None:
                    complete(seq, dict(tokens=list(tokens), text=self.tokens.decode(tokens)))
                continue
            if "admit" in event:
                job = admit(event["admit"])
                if job is not None:
                    self.journal.admit(job)
                    extra.append(job)
                    others.append(self.journal.rows[-1].confirmed)
                data = memoryview(json.dumps(job, separators=(",", ":")).encode() + b"\n")
                while data:
                    sent = self.jobs[0].stdin.write(data)
                    if not sent:
                        raise ConnectionError("Stage closed")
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
                self.journal.commit(seq, event["token"])
                check(len(others[seq - 1]) <= extra[seq - 1]["count"], "Excess output")
                continue
            times.append(time.monotonic() - start)
            stage_times.append(event.get("ns"))
            # The stage emits only after every required rank has acknowledged.
            self.journal.commit(0, event["token"])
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
        if capture is not None:
            check(all(r.get("operator_profile", {}).get("position") == capture for r in profiles),
                  "Missing operator profile")
            for row in profiles:
                record = row["operator_profile"]
                fields = record.pop("fields")
                record["events"] = [dict(zip(fields, values, strict=True)) for values in record["events"]]
                record["totals"] = {
                    name: sum(e[name] for e in record["events"])
                    for name in ("write_bytes", "readback_bytes", "copy_bytes", "host_copy_bytes",
                                 "mapped_in", "mapped_out", "submits", "wait_ns", "poll_ns")
                }
        self.thermal.update(profiles, decision)
        if self.thermal.mode != "off":
            decision["decode_quarters"] = self.thermal.decode_quarters(stage_times)
        wall = time.monotonic() - start
        if capture is not None and self.cost_table is not None:
            status = self.cost_table.record(self.identities, self.plan, profiles)
            for row in profiles:
                row["operator_profile"]["calibration"] = status
        intervals = sorted(b - a for a, b in itertools.pairwise(times))
        self.valid = True
        return dict(
            slow_decode_position=(
                len(ids) + max(range(len(times) - 1), key=lambda i: times[i+1] - times[i])
                if len(times) > 1 and requested == 1 else None
            ),
            stage_first_token_ns=stage_times[0] if stage_times else None,
            stage_decode_ns=(stage_times[-1] - stage_times[0])
            if len(stage_times) > 1 and None not in stage_times
            else None,
            interval_s={
                f"p{p}": intervals[(len(intervals) * p - 1) // 100] if intervals else None
                for p in (50, 95, 99)
            },
            transport=self.ready[0].get("data_transport", "tcp-mtls") if self.n>1 else "local",
            single_request=not (batch or admit or speculate),
            traced=position is not None or capture is not None,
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
