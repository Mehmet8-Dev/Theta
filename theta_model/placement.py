"""Request-boundary placement. The installed group remains usable until commit."""
from collections import defaultdict
from contextlib import ExitStack
from copy import copy, deepcopy
from threading import Lock
import sqlite3
import subprocess
import time
from time import monotonic_ns

from .calibration import digest
from .gguf import check
from .optimizer import accuracy, rank_plans
from .runtime import Group, profile_entries


def choose(model, spec, profiles, args):
    check(not any(getattr(args, k, None) for k in (
        "hybrid","vocab_shards")),
        "Automatic placement conflicts with a pinned split")
    sync = getattr(args, "tensor_sync", "auto")
    modes = ("single", "pipeline", "full", "ffn")
    mac = bool(getattr(args, "mac", ()))
    mac_ring = mac and getattr(args, "mac_topology", "star") == "ring"
    if mac_ring or (mac and getattr(args, "transport", "auto") == "tb-rdma" and not args.tensor):
        modes = ("single", "pipeline")
    if args.tensor:
        modes = {"full":("full",), "ffn":("ffn",), "auto":("full","ffn"),
                 "layers":("pipeline",), "adaptive":("pipeline","full","ffn")}.get(sync)
        check(modes, "Use explicit placement for the vocabulary head")
    else:
        check(sync in ("full","auto"), "Explicit tensor modes require --tensor")
    percent, blocks = getattr(args,"tensor_percent",None), getattr(args,"ffn_blocks",None)
    if percent is not None or blocks is not None or getattr(args,"reduce_block",None):
        check(args.tensor and sync != "layers", "Pinned tensor parameters require tensor mode")
        modes = tuple(m for m in modes if m in ("full", "ffn"))
        if percent is not None and sync=="auto":
            modes = ("full",)
    return rank_plans(model, spec, profiles, modes=modes, workers=getattr(args,"pin_workers",None),
                      percent=percent, blocks=blocks,
                      phase=getattr(args,"cost_phase","decode"),
                      activation=getattr(args,"activation","fp32"),
                      fixed_hub=bool(args.android) and (not getattr(args,"usb_tether",False) or
                                getattr(args,"android_only",False) or args.apk),
                      relay=getattr(args,"relay",False) or getattr(args,"usb_tether",False) or (mac and not mac_ring),
                      shell_only=args.apk, fixed_origin=mac)


def transition(current, decision, profiles, tokens, setup_ns):
    old = current["selected"]
    new = decision["selected"]
    if old["id"] == new["id"]:
        return "unchanged"
    # Both generations must fit until every replacement rank acknowledges.
    resident = dict(zip(old["workers"],old["memory"]))
    for i, mem in zip(new["workers"], new["memory"]):
        if mem["total"] + resident.get(i,{}).get("total",0) > profiles[i]["budget"]:
            return "overlap_budget"
    previous = next((p for p in decision["candidates"] if p["id"] == old["id"]), None)
    if previous is None and viable(old, profiles):
        # The best cut for this subset may have changed. Losing the old
        # cut in the search must not silently waive migration cost.
        previous = old
    if previous is not None:
        migration = max((profiles[i].get("migration_ns",setup_ns) for i in new["workers"]),default=setup_ns)
        if (previous["predicted_ns"] - new["predicted_ns"]) * tokens <= migration:
            return "migration_cost"
    return "prepare"


def viable(plan, profiles):
    return all(not profiles[i].get("unavailable") and m["total"] <= profiles[i]["budget"]
               for i, m in zip(plan["workers"], plan["memory"]))


def model_stamp(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


class Adaptive:
    def __init__(self, root, binary, arm, model, args):
        self.params = root,binary,arm,model
        self.args = args
        self.automatic = getattr(args, "optimize", False)
        self.stack = ExitStack()
        self.guard = Lock()
        self.history = defaultdict(lambda: defaultdict(list))
        self.generation = 1
        self.active = None
        self.completed = 0
        self.service = {}
        self.disconnected = {}
        self.next_check = 0

    def __getattr__(self, key):
        return getattr(self.active,key)

    def __enter__(self):
        t = monotonic_ns()
        self.active = Group(*self.params,self.args).__enter__()
        self.setup_ns = monotonic_ns()-t
        if self.automatic:
            self._last_profiles, self._last_decision = self.active.inventory, self.active.placement
        self.stack.callback(self._close)
        self.model_stamp = model_stamp(self.model.path)
        return self

    def _close(self):
        self.active.stack.close()

    def __exit__(self,*exc):
        self.stack.close()

    def _replan(self, count):
        profiles = deepcopy(self.active.base_profiles)
        returning = set()
        if self.disconnected and monotonic_ns() >= self.next_check:
            from .usb import usb_route
            self.next_check = monotonic_ns() + 5_000_000_000
            for serial, prior in self.disconnected.items():
                try:
                    route = usb_route(serial)
                except (OSError, ValueError, subprocess.SubprocessError):
                    continue
                # Provisional costs only. Group.setup rechecks the route,
                # backend and budget before any placement can commit.
                idx = 1 + self.args.android.index(serial)
                profiles[idx] = dict(deepcopy(prior), route=list(route))
                returning.add(serial)
        if self.args.profile:
            entries = profile_entries(self.args)
            check(len(entries)==len(profiles),"Changed worker inventory")
            for p,entry in zip(profiles,entries):
                if p.get("disconnected"):
                    continue
                if p.get("unavailable") and not entry.get("unavailable"):
                    # Device was absent at startup. Its actual backend and
                    # capacity must be checked when admitting the new group.
                    p.pop("unavailable")
                for k in ("ns","network_ns","links","route","bytes_per_s","reserve_bytes",
                          "embedding_ns","selection_ns","logits_ns","migration_ns","unavailable"):
                    if k in entry and not (k=="route" and (self.active.usb_paths or self.active.mac_ips)):
                        p[k] = entry[k]
                if "budget" in entry:
                    p["budget"]=min(p["capacity"],entry["budget"])
        if not self.args.profile and not self.active.cost_table:
            for i, (baseline, average) in self.service.items():
                # Compare each device with its own healthy service time.
                if average > baseline * 1.25:
                    profiles[i]["ns"] = round(profiles[i]["ns"] * average / baseline)
        if self.active.cost_table:
            target = self.args.cost_context or self.spec["context"]
            for p, key in zip(profiles, self.active.inventory_keys, strict=True):
                if key is None:
                    continue
                p.update(self.active.cost_table.lookup(
                    key, self.spec, self.args.cost_phase, target, self.args.cost_rows))
        self.can_serve = viable(self.active.placement["selected"], profiles)
        self.routes = [p.get("route") for p in profiles]
        for local in self.active.thermal.limited:
            i = self.active.placement["selected"]["workers"][local]
            p = profiles[i]
            p["ns"] *= 2
            for key in ("layer_costs","shard_costs"):
                for costs in p.get(key,{}).values():
                    for op in costs:
                        costs[op] *= 2
        if profiles == getattr(self, "_last_profiles", None):
            decision = self._last_decision
        else:
            decision = choose(self.model,self.spec,profiles,self.args)
            self._last_profiles, self._last_decision = profiles, decision
        action = transition(self.active.placement, decision, profiles, count, self.setup_ns)
        if action != "prepare":
            if action == "unchanged":
                self.active.placement = decision
            else:
                current = self.active.placement["selected"]
                updated = next((c for c in decision["candidates"] if c["id"] == current["id"]), None)
                if updated:
                    self.active.placement = dict(self.active.placement, selected=updated)
            return action
        if self.args.apk:
            # A service has only one active session. Never evict a serving APK.
            if set(self.active.placement["selected"]["workers"][1:]) & set(decision["selected"]["workers"][1:]):
                return "exclusive_worker"
        config = copy(self.args)
        if returning:
            config.offline = tuple(s for s in self.args.offline if s not in returning)
        config.generation = self.generation + 1
        config.expected_plan = decision["selected"]["id"]
        config.proposed_profiles = profiles
        t = monotonic_ns()
        prepared = Group(*self.params,config).__enter__()
        try:
            check(model_stamp(self.model.path)==self.model_stamp, "Model changed during preparation")
            check(all(j is None or j.poll() is None for j in prepared.jobs), "Worker exited before commit")
            check(prepared.plan["generation"] == self.generation+1, "Stale placement generation")
        except BaseException:
            prepared.stack.close()
            raise
        old, self.active = self.active, prepared
        if returning:
            self.args.offline = config.offline
            for serial in returning:
                self.disconnected.pop(serial)
        self.generation += 1
        self.service.clear()
        self.setup_ns = monotonic_ns()-t
        old.stack.close()
        return "committed"

    def _recover(self):
        from .usb import usb_route

        started = monotonic_ns()
        journal = self.active.journal
        self.active.stack.close()
        last = None
        rdma_recovery = getattr(self.args, "rdma_tcp_recovery", False)
        rdma_direct = getattr(self.args, "rdma_direct", False)
        for attempt in range(1, 4):
            if monotonic_ns() - started > 90_000_000_000:
                break
            cfg = copy(self.args)
            cfg.generation = self.generation + 1
            if rdma_recovery:
                cfg.transport = "tcp"
                cfg.rdma_port = []
                cfg.rdma_edge = []
                cfg.rdma_direct = False
                cfg.rdma_tcp_recovery = False
            if attempt > 1:
                time.sleep(0.15 * attempt)
            if attempt == 3 and self.automatic and not getattr(cfg,"android_only",False):
                # Preserve original indices so manual constraints cannot switch
                # to another device after a disconnect.
                offline = []
                for serial in cfg.android:
                    try:
                        usb_route(serial)
                    except (OSError, ValueError, subprocess.SubprocessError):
                        offline.append(serial)
                cfg.offline = tuple(offline)

            check(model_stamp(self.model.path)==self.model_stamp,"Model changed during recovery")
            try:
                group = Group(*self.params,cfg).__enter__()
            except (ValueError, OSError, subprocess.SubprocessError) as error:
                last = error
                continue
            try:
                check(model_stamp(self.model.path)==self.model_stamp,"Model changed during recovery")
                row = journal.restore(group,started,attempt)
            except (ConnectionError,TimeoutError) as error:
                group.stack.close()
                last = error
                continue
            except BaseException:
                group.stack.close()
                raise
            if self.automatic and not getattr(cfg,"android_only",False):
                for idx, serial in enumerate(cfg.android,1):
                    if serial in getattr(cfg,"offline",()):
                        self.disconnected.setdefault(serial,self.active.base_profiles[idx])
                    else:
                        self.disconnected.pop(serial,None)
                self.next_check = monotonic_ns() + 5_000_000_000
            self.active = group
            self.generation = cfg.generation
            self.args = cfg
            self.service.clear()
            if self.automatic:
                self._last_profiles, self._last_decision = group.inventory, group.placement
                self.routes = [p.get("route") for p in group.inventory]
            self.setup_ns = monotonic_ns()-started
            if rdma_recovery:
                row["recovery"].update(
                    previous_transport=("tb-rdma-sequence" if rdma_direct and getattr(self.args, "sequence_parallel", False)
                                        else "tb-rdma-direct" if rdma_direct else "tb-rdma-staged"),
                    transport="tcp-mtls",
                )
            return row
        raise ConnectionError("Transport recovery exhausted without a safe placement") from last

    def generate(self, prompt, count, batch=(), admit=None, complete=None):
        with self.guard:
            check(self.valid, "Previous group failed")
            check(model_stamp(self.model.path)==self.model_stamp,"Model changed since admission")
            action = "initial"
            self.can_serve = True
            if self.automatic:
                self.routes = [p.get("route") for p in self.inventory]
            if self.automatic and self.completed:
                try:
                    action = self._replan(count)
                except Exception as exc:
                    action = "rollback:" + type(exc).__name__
            check(self.can_serve or action == "committed",
                  "No safe placement and previous group unavailable or over budget")
            try:
                row = self.active.generate(prompt,count,batch,admit,complete)
            except (ConnectionError, TimeoutError):
                # A single selected phone still depends on its USB control
                # channel even though it has no inter-rank TCP socket.
                usb_device = getattr(self.args,"usb_tether",False) and any(self.active.devices)
                apple_recovery = (getattr(self.args,"rdma_tcp_recovery",False)
                                  and admit is None and complete is None)
                if self.active.valid or not (self.active.usb_peer or usb_device or apple_recovery):
                    raise
                row = self._recover()
                action = "recovered"
            self.completed += 1
            if not self.automatic:
                return row
            choice = self.active.placement["selected"]
            report = dict(generation=self.generation, action=action, selected=choice,
                          excluded=self.active.placement["excluded"], reason=self.active.placement["reason"],
                          rejected=self.active.placement["rejected"], accuracy=None)
            row["placement"] = report
            if (not batch and admit is None and len(row["tokens"])>1 and row["stage_decode_ns"]
                    and getattr(self.args,"trace_position",None) is None
                    and getattr(self.args,"profile_position",None) is None
                    and not self.active.thermal.limited and not action.startswith("rollback")
                    and getattr(self.args, "cost_phase", "decode") == "decode"):
                if not self.args.profile and not self.active.cost_table:
                    for worker, stats in zip(choice["workers"], row["profile"], strict=True):
                        if stats["layers"] and stats["peak_lanes"] <= 1:
                            current = (stats["forward_ns"] + stats["gpu_wait_ns"]) / stats["layers"]
                            if current > 0:
                                baseline, prior = self.service.get(worker, (current, current))
                                self.service[worker] = baseline, (prior + current) / 2
                try:
                    self._record(row,report)
                except sqlite3.Error as error:
                    report["history_error"] = type(error).__name__
            return row

    def _record(self,row,report):
        choice = report["selected"]
        scope = digest([self.model_stamp,
                        str(self.model.path.resolve()), row["input_ids"],row["tokens"],
                        self.args.window,self.args.backends,self.spec["context"],
                        self.args.android, getattr(self.args,"mac",()), self.args.hub,
                        getattr(self.args,"activation","fp32"),
                        self.routes, self.active.inventory_keys, self.hub, self.usb_paths, self.binary.stat().st_mtime_ns,
                        self.arm.stat().st_mtime_ns if self.args.android and self.arm else None])
        observed = row["stage_decode_ns"]/(len(row["tokens"])-1)
        values = self.history[scope]
        path = getattr(self.args,"placement_history",None)
        if path:
            from contextlib import closing
            with closing(sqlite3.connect(path,timeout=10)) as db, db:
                db.execute("CREATE TABLE IF NOT EXISTS placement_v1(scope TEXT,plan TEXT,ns REAL)")
                db.execute("INSERT INTO placement_v1 VALUES(?,?,?)",(scope,choice["id"],observed))
                values = defaultdict(list)
                for plan, ns in db.execute("SELECT plan,ns FROM placement_v1 WHERE scope=? AND ns>0",(scope,)):
                    values[plan].append(ns)
        else:
            values[choice["id"]].append(observed)
        report["accuracy"]=accuracy(choice,values)


def session(root,binary,arm,model,args):
    if getattr(args,"pin_workers",None) or (getattr(args,"usb_tether",False)
            and not (args.hybrid or getattr(args,"vocab_shards",None) or getattr(args,"tensor_sync","auto")=="head")):
        args = copy(args)
        args.optimize = True
    cls = Adaptive if (getattr(args,"optimize",False) or getattr(args,"usb_tether",False)
                      or getattr(args,"rdma_tcp_recovery",False)) else Group
    return cls(root,binary,arm,model,args)
