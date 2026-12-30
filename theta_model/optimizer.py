"""Placement on immutable rank IDs. All costs are ns per decode position."""
import itertools
import math
from collections import Counter
from statistics import median

from .calibration import digest
from .gguf import BLOCK, check, stride
from .plan import TensorBudgetError, layer_cost, tensor_parts, tensor_layout


def transfer(profiles, source, target, size, phase):
    """Never carry a link observation across endpoints or route generations."""
    p, q = profiles[source], profiles[target]
    link = p.get("links", {}).get(str(target))
    if link is not None:
        if link.get("route") == [p.get("route"), q.get("route")] and not link.get("available", True):
            raise TensorBudgetError("link unavailable")
        route = [p.get("route"), q.get("route")]
        if link.get("route") == route and all(route):
            cost = link.get(phase, {}).get(str(size))
            if cost is not None:
                check(all(type(cost.get(k, 0)) is int and cost.get(k, 0) >= 0
                          for k in ("encode", "copy", "wire", "decode")) and "wire" in cost,
                      "Invalid transfer observation")
                return sum(cost.get(k, 0) for k in ("encode", "copy", "wire", "decode"))
    # An endpoint-to-endpoint observation above already includes the relay.
    # Otherwise estimate the two independent phone-to-PC links separately.
    if p.get("usb_bridge") and q.get("usb_bridge"):
        total = 0
        for endpoint in (p,q):
            bandwidth = endpoint["bytes_per_s"]
            check(bandwidth > 0, "Invalid link bandwidth")
            total += (endpoint["network_ns"] + 1)//2 + math.ceil(size * 1_000_000_000 / bandwidth)
        return total
    rtt = max(p["network_ns"], q["network_ns"])
    bandwidth = min(p.get("bytes_per_s", 1_000_000_000), q.get("bytes_per_s", 1_000_000_000))
    check(bandwidth > 0, "Invalid link bandwidth")
    return (rtt + 1)//2 + math.ceil(size * 1_000_000_000 / bandwidth)


def memory(spec, p, weights, peak, layers, kv, linked):
    d = spec["dim"]
    cache = 8 * spec["context"] * (d // spec["heads"]) * kv * layers
    scratch = 16 * (8*d + 4*spec["ffn"] + spec["context"])
    scratch += layers * spec["context"] * 64
    if p["gpu"]:
        scratch += (1 << 20) + (32*layers+4)*(32+2048*4) + 288*d
    items = dict(weights=weights, kv=cache, workspace=max(peak, scratch),
                 network=(4 << 20) + d*16 if linked else 0,
                 driver=p.get("reserve_bytes", 16 << 20))
    items["total"] = sum(items.values())
    if items["total"] > p["budget"]:
        raise TensorBudgetError("memory")
    return items


def weight(name, kind, k, n, gpu, tied):
    raw = n*stride(kind, k)
    size = raw
    if n == 1 or (gpu and name != "token_embd" and kind not in (6,8,12,14)):
        size = max(raw, n*k*4)
    if gpu and tied and name == "token_embd" and kind in (6,8,12,14):
        size += raw
    return size, raw + (size if gpu else 0)


def pipeline(model, spec, ps):
    """Contiguous cuts with exact rank-local fixed, layer and temporary charges."""
    n, total = len(ps), spec["layers"]
    frontier = {0:(0, [0], [])}
    for rank, p in enumerate(ps):
        sums = [0]*(total+1)
        peaks = [0]*(total+1)
        for name, (shape, kind, _) in model.tensors.items():
            block = name.startswith("blk.")
            if not block and rank:
                continue
            index = int(name.split(".")[1]) + 1 if block else 0
            size, peak = weight(name.removesuffix(".weight"), kind, shape[0],
                                math.prod(shape[1:]), p["gpu"], spec["tied"])
            sums[index] += size
            peaks[index] = max(peaks[index], peak)
        nxt = {}
        for start, (ns, cuts, budgets) in frontier.items():
            used, peak = sums[0], peaks[0]
            for end in range(start+1, total+2-n+rank):
                used += sums[end]
                peak = max(peak, peaks[end])
                try:
                    mem = memory(spec,p,used,peak,end-start,spec["kv"],n>1)
                except TensorBudgetError:
                    break
                ns += layer_cost(p,end-1,spec["ffn"],p["ns"])
                if end not in nxt or ns < nxt[end][0]:
                    nxt[end] = ns, cuts+[end], budgets+[mem]
        frontier = nxt
    if total not in frontier:
        raise TensorBudgetError("memory")
    return frontier[total]


def tensor_memory(model, spec, ps, layout):
    groups = tensor_parts(model, spec, ps, layout)
    budgets = []
    for rank, (p, group) in enumerate(zip(ps, groups)):
        used = peak = 0
        for _, _, _, w in group:
            size, temporary = weight(w["name"], w["kind"], w["cols"], w["rows"],
                                     p["gpu"], rank == 0 and spec["tied"])
            used += size
            peak = max(peak, temporary)
        cut = layout["kv_cut"]
        kv = spec["kv"] if not cut else spec["kv"]-cut if rank else cut
        budgets.append(memory(spec,p,used,peak,spec["layers"],kv,True))
    return budgets


def tensor_candidates(model, spec, ps, kind, percent=None, blocks=None):
    """Rank independently aligned attention and FFN cuts by the slower branch."""
    dim, kv, hidden, layers = (spec[k] for k in ("dim","kv","ffn","layers"))
    block = max(BLOCK[t][0] for k, (_,t,_) in model.tensors.items() if k.endswith(".ffn_down.weight"))
    align = max(BLOCK[t][0] for k, (_,t,_) in model.tensors.items() if k.endswith(".attn_output.weight"))
    attn = 2*dim*(spec["heads"]+kv)//spec["heads"]
    columns = attn + 3*hidden
    calibrated = any(p.get("layer_costs") or p.get("shard_costs") for p in ps)
    if len(ps)>2:
        # Each FFN share is a whole quantization block. Replicate attention.
        units=hidden//block
        if units<len(ps) or percent is not None or blocks is not None:
            return
        rates=[1/p["ns"] for p in ps]
        bounds=[0]
        for i in range(1,len(ps)):
            target=round(units*sum(rates[:i])/sum(rates))
            bounds.append(max(bounds[-1]+1,min(target,units-len(ps)+i)))
        spans=[i*block for i in bounds]+[hidden]
        layout=dict(kv_cut=0,replicate_attention=True,ffn_cuts=[spans[1]]*layers,ffn_spans=spans)
        widths=[b-a for a,b in zip(spans,spans[1:])]
        elapsed=sum(max(layer_cost(p,l,w,p["ns"]*(attn+3*w)//columns)
                        for p,w in zip(ps,widths)) for l in range(layers))
        yield elapsed,layout,tensor_memory(model,spec,ps,layout)
        return
    pinned = None
    if percent is not None:
        pinned = tensor_layout(model, spec, percent, blocks, replicate=kind=="ffn")
    if blocks is not None:
        check(0 < blocks*block < hidden, "Invalid FFN share")
    for heads in ([0] if kind=="ffn" else range(1,kv)):
        if (pinned and heads != pinned["kv_cut"]) or dim*heads % (kv*align):
            continue
        local = (heads, kv-heads) if heads else (kv,kv)
        def score(layer, width):
            attention, ffn = [], []
            for p, h, w in zip(ps, local, (width, hidden-width)):
                a = p["ns"]*attn*h//(columns*kv)
                f = p["ns"]*3*w//columns
                exact = p.get("shard_costs", {}).get(f"{layer}/{h}/{w}", {})
                a = exact.get("attention", a)
                f = exact.get("ffn", f)
                if not heads:
                    a, f = 0, layer_cost(p, layer, w, a+f)
                attention.append(a)
                ffn.append(f)
            return max(attention) + max(ffn)

        # The left rank grows monotonically with width, the right shrinks.
        # Bound each independently before scoring even a dense (block=1) model.
        def split(width):
            return dict(kv_cut=heads, ffn_cuts=[width]*layers, replicate_attention=not heads)

        def capacity(rank):
            lo, hi = 0, hidden // block
            probe = list(ps)
            probe[1-rank] = dict(ps[1-rank], budget=math.inf)
            while hi-lo > 1:
                mid = (hi+lo)//2
                width = hidden-mid*block if rank else mid*block
                try:
                    tensor_memory(model, spec, probe, split(width))
                except TensorBudgetError:
                    hi = mid
                else:
                    lo = mid
            return lo*block

        if pinned or blocks is not None:
            layout = pinned or split(blocks*block)
            try:
                mem = tensor_memory(model, spec, ps, layout)
            except TensorBudgetError:
                continue
            yield sum(max(1, score(i,w)) for i,w in enumerate(layout["ffn_cuts"])), layout, mem
            continue
        left = capacity(0)
        if not left:
            continue
        widths = range(hidden-capacity(1), left+1, block)
        if not widths:
            continue
        # Each cut stays within the two independently feasible extrema, so
        # even the largest mixed allocation is bounded by a checked layout.
        cuts = []
        elapsed = 0
        for layer in range(layers if calibrated else 1):
            ns, _, width = min((score(layer, w), abs(2*w-hidden), w) for w in widths)
            elapsed += max(1, ns)
            cuts.append(width)
        if not calibrated:
            elapsed *= layers
            cuts *= layers
        layout = dict(kv_cut=heads, ffn_cuts=cuts, replicate_attention=not heads)
        yield elapsed, layout, tensor_memory(model, spec, ps, layout)


def rank_plans(model, spec, profiles, *, modes=("single","pipeline","full","ffn"),
               phase="decode", activation="fp32", fixed_hub=False, relay=False, shell_only=False, workers=None, percent=None, blocks=None,
               fixed_origin=False):
    check(1 <= len(profiles) <= 4, "Expected one to four worker profiles")
    if workers is not None:
        check(workers and len(set(workers)) == len(workers)
              and all(type(i) is int and 0 <= i < len(profiles) for i in workers),
              "Invalid pinned workers")
    for p in profiles:
        check(all(type(p[k]) is int for k in ("budget","ns","network_ns")) and
              p["ns"]>0 and p["budget"]>0 and p["network_ns"]>=0 and p.get("reserve_bytes",0)>=0,
              "Invalid placement cost")
        for key in ("embedding_ns", "selection_ns", "logits_ns", "migration_ns", "reserve_bytes"):
            check(type(p.get(key,0)) is int and p.get(key,0)>=0, "Invalid placement overhead")
    dim, layers = spec["dim"], spec["layers"]
    payload = {"fp32":4*dim,"auto":4*dim,"fp16":2*dim,"bf16":2*dim,"int8":dim+4}[activation]
    ranked, rejected = [], Counter()
    for n in range(1,len(profiles)+1):
        if workers is not None and n!=len(workers):
            continue
        for ids in ([tuple(workers)] if workers is not None else itertools.combinations(range(len(profiles)),n)):
            if ids[0] != 0 and (fixed_origin or shell_only or (fixed_hub and n > 1)):
                rejected["coordinator"] += 1
                continue
            ps = [profiles[i] for i in ids]
            if any(p.get("unavailable") for p in ps):
                rejected["unavailable"] += 1
                continue
            bridge = relay and n>1 and ids[0]!=0 and profiles[0].get("usb_host",False)
            def edge(i,j,size):
                if bridge:
                    return (transfer(profiles,ids[i],0,size,phase)
                            + transfer(profiles,0,ids[j],size,phase))
                return transfer(profiles,ids[i],ids[j],size,phase)
            for mode in modes:
                if (percent is not None or blocks is not None) and mode not in ("full","ffn"):
                    continue
                if (mode=="single" and n!=1 or mode=="pipeline" and n<2 or
                    mode in ("full","ffn") and (n<2 or shell_only or (n>2 and (mode!="ffn" or activation!="fp32")))):
                    continue
                try:
                    ack = max((edge(0,j,104)+edge(j,0,104) for j in range(1,n)), default=0)
                    if mode in ("single","pipeline"):
                        compute,cuts,mem = pipeline(model,spec,ps)
                        layout = None
                        if n==1:
                            network = 0
                        elif relay:
                            network = sum(edge(0,j,payload)+edge(j,0,payload) for j in range(1,n))
                        else:
                            network = sum(edge(j,(j+1)%n,payload) for j in range(n))
                    else:
                        choices = tensor_candidates(model,spec,ps,mode,percent,blocks)
                        compute, layout, mem = min(choices,key=lambda x:x[0],default=(None,None,None))
                        if layout is None:
                            raise TensorBudgetError("alignment or tensor memory")
                        cuts = []
                        if n==2:
                            network = max(edge(0,1,payload),edge(1,0,payload))*layers*(2 if mode=="full" else 1)
                        else:
                            # Conservative cost for a shared controller and ordered fan-in.
                            network = layers * sum(edge(j,0,payload)+edge(0,j,payload) for j in range(1,n))
                except TensorBudgetError as error:
                    rejected[str(error)] += 1
                    continue
                head = ps[0].get("logits_ns",0)
                embedding = max(p.get("embedding_ns",0) for p in (ps if layout else ps[:1]))
                selection = ps[0].get("selection_ns",0)
                key = digest([ids,mode,cuts,layout,activation])[:20]
                ranked.append(dict(id=key,route_kind="local" if n==1 else "usb_bridge" if bridge else "relay" if relay and n>2 else "direct",
                                   rounds=0 if n==1 else (layers*(2 if mode=="full" else 1) if layout else (2*(n-1) if relay else n)),
                                   workers=list(ids),mode=mode,cuts=cuts,layout=layout,
                                   memory=mem,compute_ns=compute,transfer_ns=network,ack_ns=ack,
                                   logits_ns=head,embedding_ns=embedding,selection_ns=selection,
                                   predicted_ns=compute+network+ack+head+embedding+selection))
    if not ranked:
        raise TensorBudgetError(f"No feasible placement: {dict(rejected)}")
    ranked.sort(key=lambda c:(c["predicted_ns"],len(c["workers"]),c["id"]))
    winner = ranked[0]
    reason = "lowest predicted service time within memory and alignment constraints"
    if "single" in modes and not any(c["mode"] == "single" for c in ranked):
        reason = "no accessible single worker has sufficient memory"
    return dict(selected=winner, candidates=ranked, rejected=dict(rejected),
                excluded=[i for i in range(len(profiles)) if i not in winner["workers"]],
                reason=reason)


def accuracy(selected, measurements):
    """Only compare successful, output-equivalent samples from one workload."""
    values = {k: median(v) for k,v in measurements.items() if v}
    actual = values.get(selected["id"])
    if not actual:
        return None
    best = min(values.values())
    return dict(measured_ns=actual, prediction_error_pct=100*(selected["predicted_ns"]/actual-1),
                compared=len(values), best_ns=best,
                regret_ns=actual-best if len(values)>1 else None,
                regret_pct=100*(actual/best-1) if len(values)>1 else None)
