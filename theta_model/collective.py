"""Choose a TCP SUM algorithm using observations for the selected rank routes."""

from .gguf import check


def select(profiles, width):
    ranks = len(profiles)

    def observed(source, target, elements):
        routes = [profiles[i].get("route") for i in (source, target)]
        link = profiles[source].get("links", {}).get(str(target), {})
        if not all(routes) or link.get("route") != routes or not link.get("available", True):
            raise LookupError
        cost = link.get("decode", {}).get(str(elements * 4))
        if cost is None:
            raise LookupError
        names = ("wire", "copy", "encode", "decode")
        check("wire" in cost and all(type(cost.get(k, 0)) is int and cost.get(k, 0) >= 0 for k in names),
              "Invalid collective link observation")
        return sum(cost.get(k, 0) for k in names)

    def direct():
        return (sum(observed(rank, 0, width) for rank in range(1, ranks))
                + max(observed(0, rank, width) for rank in range(1, ranks)))

    def ring():
        def cost(phase, round):
            cost = []
            for rank in range(ranks):
                shard = (rank - round + phase) % ranks
                elements = width // ranks + int(shard < width % ranks)
                cost.append(observed(rank, (rank + 1) % ranks, elements))
            return max(cost)
        return sum(cost(phase, round) for phase in range(2) for round in range(ranks - 1))

    def recursive():
        if ranks & (ranks - 1):
            raise LookupError
        return sum(max(observed(rank, rank ^ (1 << round), width) for rank in range(ranks))
                   for round in range(ranks.bit_length() - 1))

    def tree(root=0):
        up, down = [], []
        for child in range(2 * root + 1, min(2 * root + 3, ranks)):
            ready, delivered = tree(child)
            up.append(ready + observed(child, root, width))
            down.append(observed(root, child, width) + delivered)
        return sum(up), sum(down)

    estimates = {}
    for name, estimate in (("direct", direct), ("ring", ring), ("recursive", recursive),
                           ("tree", lambda: sum(tree()))):
        try:
            estimates[name] = estimate()
        except LookupError:
            continue
    # Require a calibrated reference before substituting a different algorithm.
    if "direct" not in estimates:
        return "direct", estimates
    return min(estimates, key=estimates.__getitem__), estimates
