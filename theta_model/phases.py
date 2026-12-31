"""Private prefill/decode CPU groups with transactional KV handoff."""

import hashlib
import json
import shutil
import secrets
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from copy import copy
from pathlib import Path
from threading import Lock

from .gguf import check
from .runtime import Group


class Phases:
    def __init__(self, source, target, root):
        self.source, self.target, self.root = source, target, root
        self.prefill_lock, self.decode_lock = Lock(), Lock()

    def generate(self, prompt, count):
        source, target = self.source, self.target
        ids = source.tokens.encode(prompt)
        check(0 < count and len(ids) + count <= source.spec["context"], "Request exceeds context")
        if count == 1:
            with self.prefill_lock:
                return dict(source.generate(prompt, count), phase_handoff={"mode": "prefill_only"})
        transfer = secrets.token_hex(16)
        directory = self.root / transfer
        directory.mkdir(mode=0o700)
        try:
            return self._run(prompt, ids, count, transfer)
        finally:
            shutil.rmtree(directory)

    def _run(self, prompt, ids, count, transfer):
        source, target = self.source, self.target
        with self.prefill_lock:
            first = source.generate(prompt, 1, handoff={"mode": "export", "id": transfer})
        if not first["tokens"]:
            return dict(first, phase_handoff={"mode": "prefill_eos"})
        seed = first["tokens"][0]
        try:
            receipts = {}
            for rank in first["profile"]:
                for layer, digest in rank["kv_exported_layers"]:
                    check(layer not in receipts, "Duplicate KV layer receipt")
                    receipts[layer] = digest
            check(set(receipts) == set(range(source.spec["layers"])), "Incomplete KV layer receipts")
            with self.decode_lock:
                rest = target.generate(
                    prompt, count - 1, replay_ids=[*ids, seed],
                    handoff={"mode": "import", "id": transfer, "source": source.digest,
                             "layers": [receipts[i] for i in range(len(receipts))]},
                )
                check(all(rank["kv_imported_tokens"] == len(ids) for rank in rest["profile"]),
                      "Decode group did not acknowledge the imported prefix")
        except (ValueError, OSError, RuntimeError, KeyError):
            # Stage events are buffered by Group.generate. If decode loses
            # admission, restart the complete request on the prefill group.
            with self.prefill_lock:
                return dict(source.generate(prompt, count), phase_handoff={"mode": "prefill_replay"})
        tokens = [seed, *rest["tokens"]]
        return dict(
            input_ids=ids, tokens=tokens, text=source.tokens.decode(tokens),
            phase_handoff={"mode": "split", "imported_tokens": len(ids), "layers": len(receipts),
                           "prefill_ranks": source.n, "decode_ranks": target.n},
            prefill_profile=first["profile"], decode_profile=rest["profile"],
        )


@contextmanager
def open_phases(repo, binary, arm, model, args):
    sizes = [int(n) for n in args.phase_split.split(",")]
    check(len(sizes) == 2 and all(1 <= n <= min(4, model.spec(args.context)["layers"]) for n in sizes),
          "Use --phase-split PREFILL_RANKS,DECODE_RANKS with one to four ranks per phase")
    unsupported = ("mac", "c2_worker", "android", "android_only", "apk", "usb_tether",
                   "tensor", "sequence_parallel", "hybrid", "optimize", "prefix_cache", "speculate",
                   "ane_bundle", "ane_tensor_bundles", "ane", "metal4_ml_bundle", "transport_record", "prepare_pair", "rdma_port",
                   "rdma_edge", "rdma_direct", "rdma_tcp_recovery", "cost_table", "profile")
    check(args.op == "run" and args.groups == args.ranks == 1 and args.backends == "cpu"
          and getattr(args, "collective", "direct") == "direct"
          and getattr(args, "transport", "auto") in ("auto", "tcp")
          and getattr(args, "activation", "fp32") == "fp32"
          and getattr(args, "trace_position", None) is None
          and getattr(args, "profile_position", None) is None
          and not any(getattr(args, option, None) for option in unsupported),
          "Phase split requires private local CPU pipeline stages")
    limits = args.memory.split(",")
    if len(limits) == 1:
        limits *= sum(sizes)
    check(len(limits) == sum(sizes), "Specify one memory budget or one per phase rank")

    def model_digest():
        with model.path.open("rb") as file:
            return hashlib.file_digest(file, "sha256").hexdigest()

    model_id = model_digest()
    with ExitStack() as stack:
        root = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="theta-kv-")))
        groups = []
        start = 0
        for role, size in zip(("prefill", "decode"), sizes, strict=True):
            child = copy(args)
            child.ranks = size
            child.memory = ",".join(limits[start:start + size])
            child.window = args.window if role == "prefill" else 1
            child.prefill_chunk = getattr(args, "prefill_chunk", None) if role == "prefill" else None
            child.pipeline_depth = None
            child.handoff = dict(role=role, directory=str(root), model=model_id)
            groups.append(stack.enter_context(Group(repo, binary, arm, model, child)))
            start += size
        check(model_digest() == model_id, "Model changed while preparing phase groups")
        yield Phases(*groups, root)


def run_phases(repo, binary, arm, model, args):
    check(1 <= args.repeat <= 1000 and len(args.also) < 32, "Invalid phase request count")
    with open_phases(repo, binary, arm, model, args) as phases, ThreadPoolExecutor(2) as executor:
        for _ in range(args.repeat):
            results = executor.map(lambda prompt: phases.generate(prompt, args.tokens),
                                   [args.prompt, *args.also])
            for result in results:
                print(json.dumps(result, ensure_ascii=False), flush=True)
