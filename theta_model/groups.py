"""One isolated rank group per model replica, with a common request router."""

import json
import secrets
from contextlib import ExitStack, contextmanager
from copy import copy
from threading import Lock

from .gguf import check
from .placement import session
from .server import Scheduler, serve


def partition(args):
    """Deal local ranks first, then phones. Preserve original per-rank quotas."""
    check(2 <= args.groups <= 4, "Expected two to four groups")
    check(args.ranks > 0, "Invalid local rank count")
    check(len(set(args.android)) == len(args.android), "Duplicate Android device")
    check(not args.android_only or args.android, "Missing Android device")
    check(args.ranks <= 4 * args.groups, "Too many local ranks")
    local = 0 if args.android_only else args.ranks
    devices = [None] * local + list(args.android)
    count = len(devices)
    check(args.groups <= count <= args.groups * 4, "Need one to four ranks per group")

    def expand(value):
        items = value.split(",")
        if len(items) == 1:
            items *= count
        check(len(items) == count, "Expected one value or one per physical rank")
        return items

    names, limits = expand(args.backends), expand(args.memory)
    profiles = json.loads(args.profile.read_text()) if args.profile else None
    if profiles is not None:
        check(isinstance(profiles, list) and len(profiles) == count, "Profile count mismatch")
    session = secrets.token_hex(12)
    hubs = args.hub.split(",")
    check(len(hubs) in (1, args.groups), "Use one --hub IP or one per group")
    result = []
    for index in range(args.groups):
        ranks = list(range(index, count, args.groups))
        phones = [devices[i] for i in ranks if devices[i] is not None]
        hosts = len(ranks) - len(phones)
        check(not phones or hosts <= 1, "Use at most one PC rank per Android group")
        check(not args.tensor or len(ranks) == 2, "Tensor groups need two ranks each")
        check(not args.hybrid or len(ranks) > 1, "Hybrid groups need at least two ranks")
        check(not args.apk or hosts > 0, "An independent Android coordinator needs shell mode")

        child = copy(args)
        child.group_id = f"{session}-{index}"
        child.groups = 1
        child.hub = hubs[index] if len(hubs) > 1 else hubs[0]
        child.ranks = max(1, hosts)
        child.android_only = not hosts
        child.android = phones
        child.apk = bool(args.apk and phones)
        child.backends = ",".join(names[i] for i in ranks)
        child.memory = ",".join(limits[i] for i in ranks)
        if profiles is not None:
            child.group_indices = ranks
        result.append(child)
    return result


class Router:
    """Admission is atomic. Each group owns its stream, queue and cancellation."""

    def __init__(self, groups, continuous=False):
        self.lock = Lock()
        self.cursor = 0
        self.lanes = [Scheduler(g, continuous=continuous, owned=True) for g in groups]

    @property
    def closed(self):
        return all(lane.closed for lane in self.lanes)

    def status(self):
        return [dict(group=i, **lane.status()) for i, lane in enumerate(self.lanes)]

    def enqueue(self, text, count):
        with self.lock:
            n = len(self.lanes)
            def priority(i):
                lane = self.lanes[i]
                group = lane.group
                placement = getattr(group, "placement", None)
                ns = placement["selected"]["predicted_ns"] if placement else 1
                hot = bool(getattr(getattr(group, "thermal", None), "limited", []))
                cost = (lane.load()+1) * ns * (2 if hot else 1)
                return cost, (i-self.cursor)%n
            for index in sorted(range(n),key=priority):
                try:
                    future = self.lanes[index].enqueue(text, count)
                except RuntimeError:
                    continue
                self.cursor = (index + 1) % n
                return index, future
        raise RuntimeError("No compute group available")

    def submit(self, text, count):
        index, future = self.enqueue(text, count)
        try:
            return dict(future.result(), group=index)
        except Exception as exc:
            raise RuntimeError(f"Group {index} failed") from exc

    def cancel(self, index):
        check(0 <= index < len(self.lanes), "Unknown group")
        self.lanes[index].close(abort=True)

    def close(self):
        for lane in self.lanes:
            lane.close(abort=True)
        for lane in self.lanes:
            lane.worker.join()


@contextmanager
def open_groups(root, binary, arm, model, args):
    configs = partition(args)
    continuous = getattr(args, "continuous", False)
    check(
        not continuous or (args.window in (2, 4) and not args.hybrid),
        "Continuous mode needs two or four pipeline slots",
    )
    with ExitStack() as stack:
        groups = [
            stack.enter_context(session(root, binary, arm, model, config)) for config in configs
        ]
        router = Router(groups, continuous)
        stack.callback(router.close)
        yield groups, router


def run_groups(root, binary, arm, model, args, data):
    with open_groups(root, binary, arm, model, args) as (groups, router):
        print(json.dumps(dict(groups=router.status())), flush=True)
        if args.op == "serve":
            return serve(groups[0], data, args.port, router=router)
        check(1 <= args.repeat <= 1000, "Expected 1–1000 requests")
        check(len(args.also) < 32, "At most 32 independent prompts")
        failed = False
        for _ in range(args.repeat):
            jobs = [router.enqueue(text, args.tokens) for text in [args.prompt, *args.also]]
            for position, (index, future) in enumerate(jobs):
                try:
                    result = future.result()
                except Exception:
                    failed = True
                    result = dict(error="group_failed")
                print(json.dumps(dict(group=index, prompt_index=position, **result)), flush=True)
        if failed:
            raise RuntimeError("One or more groups failed")
