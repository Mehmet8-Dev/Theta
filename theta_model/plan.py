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


def schedule(model, spec, profiles, hybrid):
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
    # DP over contiguous cuts. Minimise worst stage service time, break ties by sum.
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
                if end not in nxt or score < nxt[end]:
                    nxt[end] = score
        prev = nxt
    check(spec["layers"] in prev, "Insufficient rank memory for the stages and KV cache")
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


def stage_files(model, spec, profiles, hybrid, root, pins):
    cuts, split = schedule(model, spec, profiles, hybrid)
    weights, hashes = [], []
    with model.path.open("rb") as src:
        for i, group in enumerate(parts(model, spec, cuts, split)):
            digest = hashlib.sha256()
            bundles = list(fused_groups(group, profiles[i]["gpu"]))
            with (root / f"{i}.bin").open("xb") as dest:
                for key, rows, cols, _ in (item for bundle, _ in bundles for item in bundle):
                    for block in model.blocks(src, key, rows, cols):
                        dest.write(block)
                        digest.update(block)
            weights.append([desc for _, desc in bundles])
            hashes.append(digest.hexdigest())
    return dict(spec=spec, cuts=cuts, split=split, weights=weights, hashes=hashes, pins=pins)
