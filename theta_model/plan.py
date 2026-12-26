"""Stage ownership and measured placement. Profiles are per process/device."""

import hashlib
import math

from .gguf import BLOCK, check, stride


def parts(model, spec, cuts, split):
    groups = [[] for _ in cuts[1:]]
    for key, (shape, t, _) in model.tensors.items():
        name = key.removesuffix(".weight")
        k = shape[0]
        n = math.prod(shape[1:])
        owners = [0]
        if name.startswith("blk."):
            layer = int(name.split(".")[1])
            owners = [i for i, (a, b) in enumerate(zip(cuts, cuts[1:])) if a <= layer < b]
        shared = split and name.startswith("blk.0.ffn_")
        for i in range(len(groups)) if shared else owners:
            rows, cols = (0, n), (0, k)
            if shared and name.endswith(("gate", "up")):
                rows = split[i : i + 2]
            if shared and name.endswith("down"):
                cols = split[i : i + 2]
            groups[i].append(
                (
                    key,
                    rows,
                    cols,
                    dict(name=name, kind=t, cols=cols[1] - cols[0], rows=rows[1] - rows[0]),
                )
            )
    return groups


def schedule(model, spec, profiles, hybrid, *, latency=False):
    n = len(profiles)
    check(1 <= n <= min(4, spec["layers"]) and (not hybrid or n > 1), "Need 1–4 nonempty stages")
    check(
        all(p["ns"] > 0 and p["budget"] > 0 and p["network_ns"] >= 0 for p in profiles),
        "Invalid calibration",
    )
    split = []
    if hybrid:
        block = BLOCK[model.tensors["blk.0.ffn_down.weight"][1]][0]
        units = spec["ffn"] // block
        check(units >= n, "Not enough aligned FFN blocks for hybrid")
        sizes = [1] * n
        for _ in range(units - n):
            i = min(
                range(n),
                key=lambda j: profiles[j]["ns"] * (sizes[j] + 1) + profiles[j]["network_ns"],
            )
            sizes[i] += 1
        split = [0]
        for size in sizes:
            split.append(split[-1] + size * block)
    # Calculate exact per-rank weight + KV costs before selecting any cuts.
    costs = [[0] * spec["layers"] for _ in profiles]
    fixed = [0] * n
    for i, p in enumerate(profiles):
        kv = 8 * spec["context"] * spec["dim"] * spec["kv"] // spec["heads"]
        for key, (shape, t, _) in model.tensors.items():
            k = shape[0]
            rows = math.prod(shape[1:])
            shared = hybrid and key.startswith("blk.0.ffn_")
            if shared:
                if key.endswith(("gate.weight", "up.weight")):
                    rows = split[i + 1] - split[i]
                if key.endswith("down.weight"):
                    k = split[i + 1] - split[i]
            raw = rows * stride(t, k)
            cost = (
                rows * k * 4
                if p["gpu"] and t not in (6, 8, 12, 14) and rows > 1 and key != "token_embd.weight"
                else raw
            )
            if p["gpu"] and key == "token_embd.weight" and spec["tied"] and t in (6, 8, 12, 14):
                cost += raw
            if shared:
                fixed[i] += cost
            elif key.startswith("blk."):
                costs[i][int(key.split(".")[1])] += cost
            elif i == 0:
                fixed[i] += cost
        costs[i] = [c + kv for c in costs[i]]
    # With one stream, layers on different ranks are sequential. For
    # throughput across independent rows, minimize bottleneck service time.
    def objective(slow, total, cuts):
        return (total, slow, cuts) if latency else (slow, total, cuts)

    prev = {0: (0, 0, [0])}
    for i, p in enumerate(profiles):
        nxt = {}
        for start, (slow, total, cuts) in prev.items():
            used = fixed[i]
            for end in range(start + 1, spec["layers"] + 2 - n + i):
                used += costs[i][end - 1]
                if used > p["budget"]:
                    break
                elapsed = (end - start) * p["ns"] + p["network_ns"]
                score = (max(slow, elapsed), total + elapsed, cuts + [end])
                if end not in nxt or objective(*score) < objective(*nxt[end]):
                    nxt[end] = score
        prev = nxt
    if spec["layers"] not in prev:
        raise TensorBudgetError("Insufficient rank memory for the stages and KV cache")
    cuts = prev[spec["layers"]][2]
    return cuts, split


def fused_groups(group, gpu):
    # Place compatible rows back to back without buffering a second copy.
    remaining = {item[-1]["name"]: item for item in group}
    for name, item in list(remaining.items()):
        if name not in remaining:
            continue
        desc = item[-1]
        if gpu and desc["kind"] in (6, 8, 12, 14):
            prefix, _, op = name.rpartition(".")
            for ops, target in (
                (("ffn_gate", "ffn_up"), "ffn_swiglu"),
                (("attn_q", "attn_k", "attn_v"), "attn_qkv"),
            ):
                names = [prefix + "." + suffix for suffix in ops]
                if op not in ops or not all(key in remaining for key in names):
                    continue
                parts = [remaining[key][-1] for key in names]
                rows = sum(t["rows"] for t in parts)
                if (
                    rows <= 65535
                    and rows * stride(desc["kind"], desc["cols"]) <= 64 << 20
                    and all((t["kind"], t["cols"]) == (desc["kind"], desc["cols"]) for t in parts)
                ):
                    yield (
                        [remaining.pop(key) for key in names],
                        dict(desc, name=prefix + "." + target, rows=rows),
                    )
                    break
        if name in remaining:
            yield [remaining.pop(name)], desc


def tensor_layout(model, spec, percent, ffn_blocks=None, *, replicate=False):
    check(type(percent) is int and 0 < percent < 100, "Invalid tensor percentage")
    check(replicate or spec["kv"] * percent % 100 == 0, "Need whole KV heads (even KV count for 50%)")
    flags = {"replicate_attention": True} if replicate else {}
    kv_cut = 0 if replicate else spec["kv"] * percent // 100
    # Distribute fractional blocks across layers without requantizing weights.
    block = max(
        BLOCK[t][0] for k, (_, t, _) in model.tensors.items() if k.endswith(".ffn_down.weight")
    )
    if ffn_blocks is not None:
        check(
            type(ffn_blocks) is int and 0 < ffn_blocks * block < spec["ffn"],
            "FFN split must leave at least one block on both ranks",
        )
        return dict(
            kv_cut=kv_cut, ffn_cuts=[block * ffn_blocks] * spec["layers"], **flags
        )
    unit = spec["ffn"] * percent
    denom = 100 * block
    check(spec["layers"] * unit % denom == 0, "Cannot split FFN blocks exactly")
    cuts = [
        block * (((l + 1) * unit) // denom - (l * unit) // denom) for l in range(spec["layers"])
    ]
    check(all(0 < c < spec["ffn"] for c in cuts), "Empty FFN shard")
    return dict(kv_cut=kv_cut, ffn_cuts=cuts, **flags)


def tensor_parts(model, spec, profiles, layout=None, vocab_shards=None):
    """Two GQA shards, with replicated input embeddings and local KV."""
    check(len(profiles) == 2, "Need two ranks")
    layout = layout or tensor_layout(model, spec, 50)
    kv = layout["kv_cut"]
    replicate = layout.get("replicate_attention", False)
    groups = [[], []]
    for i, profile in enumerate(profiles):
        used = (
            8
            * spec["context"]
            * (spec["dim"] // spec["heads"])
            * (spec["kv"] if replicate else (kv if i == 0 else spec["kv"] - kv))
            * spec["layers"]
        )
        for key, (shape, kind, _) in model.tensors.items():
            name = key.removesuffix(".weight")
            op = name.split(".")[-1]
            if not vocab_shards and i and op in ("output", "output_norm"):
                continue
            k, n = shape[0], math.prod(shape[1:])
            rows, cols = (0, n), (0, k)
            if vocab_shards and op == "output":
                rows = (0, n // 2) if i == 0 else (n // 2, n)
            if op.startswith("ffn_") and op != "ffn_norm":
                cut = layout["ffn_cuts"][int(name.split(".")[1])]
            elif op in ("attn_q", "attn_k", "attn_v", "attn_output"):
                cut = (k if op == "attn_output" else n) * kv // spec["kv"]
            if replicate and op.startswith("attn_"):
                pass  # full Q/K/V, output and norm on both ranks
            elif op in ("attn_q", "attn_k", "attn_v", "ffn_gate", "ffn_up"):
                rows = (0, cut) if i == 0 else (cut, n)
            elif op in ("attn_output", "ffn_down"):
                cols = (0, cut) if i == 0 else (cut, k)
            width, height = cols[1] - cols[0], rows[1] - rows[0]
            size = stride(kind, width) * height
            if profile["gpu"] and height > 1:
                if op == "token_embd":
                    if not vocab_shards and i == 0 and spec["tied"] and kind in (6, 8, 12, 14):
                        size *= 2
                elif kind not in (6, 8, 12, 14):
                    size = 4 * width * height
            used += size
            groups[i].append((key, rows, cols, dict(name=name, kind=kind, cols=width, rows=height)))
            if vocab_shards and spec["tied"] and op == "token_embd":
                span = (0, n // 2) if i == 0 else (n // 2, n)
                count = span[1] - span[0]
                head = dict(name="output", kind=kind, cols=k, rows=count)
                groups[i].append((key, span, (0, k), head))
                dense = profile["gpu"] and kind not in (6, 8, 12, 14)
                used += count * (4 * k if dense else stride(kind, k))
        if used > profile["budget"]:
            raise TensorBudgetError(f"Tensor rank {i} exceeds memory budget")
    return groups


class TensorBudgetError(ValueError):
    """An otherwise valid layout exceeds a rank's weight and KV budget."""


def balanced_ffn(model, spec, profiles, vocab_shards):
    """Minimize the slower rank's work including replicated attention."""
    check(len(profiles) == 2, "Need two rank costs")
    costs = [p.get("ns", 1) for p in profiles]
    check(all(v > 0 for v in costs), "Invalid tensor calibration")
    block = max(BLOCK[t][0] for k, (_, t, _) in model.tensors.items()
                if k.endswith(".ffn_down.weight"))
    units = spec["ffn"] // block
    if units < 2:
        raise TensorBudgetError("FFN requires two aligned blocks")
    # Q, K, V and output columns, plus gate/up/down per FFN channel.
    attention = 2 * spec["dim"] * (spec["heads"] + spec["kv"]) // spec["heads"]
    columns = attention + 3 * spec["ffn"]

    def score(left):
        work = [attention + 3 * block * share for share in (left, units - left)]
        return max(c * w for c, w in zip(costs, work)), abs(2 * left - units)

    # Equal devices keep the alternating split for odd block counts.
    candidates = sorted(range(1, units), key=score)
    if costs[0] == costs[1] and units % 2 and spec["layers"] % 2 == 0:
        candidates.insert(0, None)
    for blocks in candidates:
        layout = tensor_layout(model, spec, 50, blocks, replicate=True)
        try:
            groups = tensor_parts(model, spec, profiles, layout, vocab_shards)
        except TensorBudgetError:
            continue
        estimate = sum(score(cut // block)[0] for cut in layout["ffn_cuts"]) // columns
        return layout, groups, estimate
    raise TensorBudgetError("No replicated FFN split fits both memory budgets")


def stage_files(
    model, spec, profiles, hybrid, root, pins, tensor=False, tensor_percent=None, ffn_blocks=None,
    vocab_shards=None, reduce_block=None, tensor_sync="full",
):
    check(tensor or tensor_sync in ("full", "auto"), "Selected sync mode requires --tensor")
    check(tensor_sync in ("auto", "full", "ffn", "layers", "adaptive"), "Invalid tensor sync mode")
    if tensor_sync in ("layers", "adaptive"):
        check(not hybrid and len(profiles) == 2 and tensor_percent is None and ffn_blocks is None
              and not vocab_shards and not reduce_block, "Layer planning requires two unconstrained ranks")
    check(tensor or not (vocab_shards or reduce_block), "Vocabulary and reduction options need --tensor")
    check(vocab_shards in (None, "rank0", "pc"), "Unknown vocabulary selection mode")
    check(reduce_block in (None, 512, 1024, 2048, 4096, 8192), "Invalid reduction block")
    check(not vocab_shards or spec["vocab"] >= 2, "Vocabulary too small")
    check(tensor or ffn_blocks is None, "--ffn-blocks requires --tensor")
    check(tensor or tensor_percent is None, "--tensor-percent requires --tensor")
    layout = None
    if tensor:
        check(not hybrid, "Choose either tensor or hybrid")
        cuts, split = [], []

        percent = 50 if tensor_percent is None else tensor_percent
        # Explicit attention shares keep their original meaning in auto mode.
        if tensor_sync == "ffn" or (tensor_sync in ("auto", "adaptive") and tensor_percent is None):
            try:
                if ffn_blocks is None and tensor_percent is None:
                    layout, groups, estimate = balanced_ffn(model, spec, profiles, vocab_shards)
                else:
                    layout = tensor_layout(model, spec, percent, ffn_blocks, replicate=True)
                    groups = tensor_parts(model, spec, profiles, layout, vocab_shards)
            except TensorBudgetError:
                if tensor_sync == "ffn":
                    raise
                layout = None
        if tensor_sync in ("layers", "adaptive"):
            try:
                candidate, _ = schedule(model, spec, profiles, False, latency=True)
            except TensorBudgetError:
                if tensor_sync == "layers":
                    raise
            else:
                network = max(p["network_ns"] for p in profiles)
                serial = sum((b - a) * p["ns"] for a, b, p in zip(candidate, candidate[1:], profiles))
                # A projection probe omits per-layer mapping and submission.
                # Prefer one round trip in a close race (10% guard band).
                if layout is None or 10 * (estimate + spec["layers"] * network) >= 9 * (serial + network):
                    cuts, tensor, layout = candidate, False, None
                    groups = parts(model, spec, cuts, [])
        if tensor and layout is None:
            layout = tensor_layout(model, spec, percent, ffn_blocks)
            groups = tensor_parts(model, spec, profiles, layout, vocab_shards)
    else:
        cuts, split = schedule(model, spec, profiles, hybrid)
        groups = parts(model, spec, cuts, split)
    weights, hashes = [], []
    with model.path.open("rb") as src:
        for i, group in enumerate(groups):
            digest = hashlib.sha256()
            bundles = list(fused_groups(group, profiles[i]["gpu"]))
            with (root / f"{i}.bin").open("xb") as dest:
                for key, rows, cols, _ in (item for bundle, _ in bundles for item in bundle):
                    for block in model.blocks(src, key, rows, cols):
                        dest.write(block)
                        digest.update(block)
            weights.append([desc for _, desc in bundles])
            hashes.append(digest.hexdigest())
    return dict(
        spec=spec,
        tensor=tensor,
        tensor_layout=layout,
        vocab_shards=vocab_shards,
        reduce_block=reduce_block,
        cuts=cuts,
        split=split,
        weights=weights,
        hashes=hashes,
        pins=pins,
    )
