"""Stage ownership and measured placement. Profiles are per process/device."""

import hashlib
import math
import mmap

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


def layer_cost(profile, layer, hidden, fallback):
    """Use a measured width only when it matches exactly."""
    return profile.get("layer_costs", {}).get(str(layer), {}).get(str(hidden), fallback)


def span_cost(profile, start, end, hidden):
    return sum(layer_cost(profile, layer, hidden, profile["ns"]) for layer in range(start, end))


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
            elapsed = p["network_ns"]
            for end in range(start + 1, spec["layers"] + 2 - n + i):
                used += costs[i][end - 1]
                if used > p["budget"]:
                    break
                width = split[i+1] - split[i] if hybrid and end == 1 else spec["ffn"]
                elapsed += layer_cost(p, end-1, width, p["ns"])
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
    spans = (layout or {}).get("ffn_spans")
    check(len(profiles) == 2 or (spans and len(spans)==len(profiles)+1
          and spans[0]==0 and spans[-1]==spec["ffn"] and all(a<b for a,b in zip(spans,spans[1:]))
          and layout.get("replicate_attention") and not vocab_shards), "Invalid tensor group")
    layout = layout or tensor_layout(model, spec, 50)
    kv = layout["kv_cut"]
    replicate = layout.get("replicate_attention", False)
    groups = [[] for _ in profiles]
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
            if spans and op in ("ffn_gate","ffn_up"):
                rows = spans[i], spans[i+1]
            elif spans and op=="ffn_down":
                cols = spans[i], spans[i+1]
            elif replicate and op.startswith("attn_"):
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

    def layer_time(layer, left):
        times = []
        for profile, cost, share in zip(profiles, costs, (left, units-left)):
            width = block * share
            fallback = cost * (attention + 3 * width)
            measured = layer_cost(profile, layer, width, None)
            times.append(measured * columns if measured is not None else fallback)
        return max(times)

    calibrated = any(p.get("layer_costs") for p in profiles)

    def score(left):
        if calibrated:
            total = sum(layer_time(layer, left) for layer in range(spec["layers"]))
        else:
            total = spec["layers"] * layer_time(0, left)
        return total, abs(2 * left - units)

    candidates = sorted(range(1, units), key=score)
    if costs[0] == costs[1] and units % 2 and spec["layers"] % 2 == 0:
        alternate = sum(layer_time(i, units//2 + i%2) for i in range(spec["layers"]))
        if alternate <= score(candidates[0])[0]:
            candidates.insert(0, None)
    for blocks in candidates:
        layout = tensor_layout(model, spec, 50, blocks, replicate=True)
        try:
            groups = tensor_parts(model, spec, profiles, layout, vocab_shards)
        except TensorBudgetError:
            continue
        estimate = sum(layer_time(i, cut // block) for i, cut in enumerate(layout["ffn_cuts"])) // columns
        return layout, groups, estimate
    raise TensorBudgetError("No replicated FFN split fits both memory budgets")


def head_parts(model, spec, profiles, percent):
    """Keep KV on rank zero and divide the output rows across both devices."""
    check(len(profiles) == 2 and spec["vocab"] >= 4, "Need two nonempty head shards")
    check(percent is None or (type(percent) is int and 0 < percent < 100), "Invalid head split")
    costs = [p["ns"] for p in profiles]
    check(min(costs) > 0, "Invalid head calibration")
    total = spec["vocab"]
    cut = round(total * (costs[1] / sum(costs) if percent is None else percent / 100))
    groups = [[], []]
    fixed = [8 * spec["context"] * spec["layers"] * spec["kv"] * (spec["dim"] // spec["heads"]), 0]
    for key, (shape, kind, _) in model.tensors.items():
        name = key.removesuffix(".weight")
        if name == "output":
            continue
        k, n = shape[0], math.prod(shape[1:])
        for rank in ([0, 1] if name == "output_norm" else [0]):
            dense = (profiles[rank]["gpu"] and n > 1 and name != "token_embd"
                     and kind not in (6, 8, 12, 14))
            fixed[rank] += n * (4 * k if dense else stride(kind, k))
            groups[rank].append((key, (0, n), (0, k), dict(name=name, kind=kind, cols=k, rows=n)))
    key = "token_embd.weight" if spec["tied"] else "output.weight"
    (k, n), kind, _ = model.tensors[key]
    check((k, n) == (spec["dim"], total), "Unexpected vocabulary dimensions")
    capacity = [(p["budget"] - used) // (4 * k if p["gpu"] and kind not in (6, 8, 12, 14)
                                         else stride(kind, k)) for p, used in zip(profiles, fixed)]
    low, high = max(2, total - capacity[1]), min(total - 2, capacity[0])
    if percent is None:
        cut = max(low, min(high, cut))
    check(low <= cut <= high, "Head split exceeds budget or leaves fewer than two rows")
    for group, span in zip(groups, [(0, cut), (cut, total)]):
        group.append((key, span, (0, k), dict(name="output", kind=kind, cols=k, rows=span[1]-span[0])))
    return groups, cut


def stage_files(
    model, spec, profiles, hybrid, root, pins, tensor=False, tensor_percent=None, ffn_blocks=None,
    vocab_shards=None, reduce_block=None, tensor_sync="full", placement=None,
):
    check(tensor or tensor_sync in ("full", "auto"), "Selected sync mode requires --tensor")
    check(tensor_sync in ("auto", "full", "ffn", "layers", "adaptive", "head"), "Invalid tensor sync mode")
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
    head_cut = None
    if placement is not None:
        layout = placement["layout"]
        cuts, split = placement["cuts"], []
        tensor = layout is not None
        groups = (tensor_parts(model, spec, profiles, layout) if tensor
                  else parts(model, spec, cuts, split))
    elif tensor_sync == "head":
        check(not hybrid and not vocab_shards and reduce_block is None and ffn_blocks is None,
              "Head mode cannot combine with another split")
        groups, head_cut = head_parts(model, spec, profiles, tensor_percent)
        tensor, vocab_shards, cuts, split = False, "rank0", [0, spec["layers"], spec["layers"]], []
    elif tensor:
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
                serial = sum(span_cost(p, a, b, spec["ffn"]) for a, b, p in zip(candidate, candidate[1:], profiles))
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
    with (model.path.open("rb") as source,
          mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as mapped,
          memoryview(mapped) as src):
        for i, group in enumerate(groups):
            digest = hashlib.sha256()
            bundles = list(fused_groups(group, profiles[i]["gpu"]))
            with (root / f"{i}.bin").open("xb") as dest:
                for key, rows, cols, _ in (item for bundle, _ in bundles for item in bundle):
                    for block in model.blocks(src, key, rows, cols):
                        with block:
                            dest.write(block)
                            digest.update(block)
            weights.append([desc for _, desc in bundles])
            hashes.append(digest.hexdigest())
    return dict(
        spec=spec,
        tensor=tensor,
        tensor_layout=layout,
        head_cut=head_cut,
        vocab_shards=vocab_shards,
        reduce_block=reduce_block,
        cuts=cuts,
        split=split,
        weights=weights,
        hashes=hashes,
        pins=pins,
    )
