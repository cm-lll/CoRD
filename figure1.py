"""Figure 1. Each eligible five-node set is exactly one connected component."""
from collections import Counter
from itertools import combinations, permutations

TYPES = (0, 0, 1, 1, 2)
# Circles 0,1. Squares 2,3. Triangle 4. Edge labels 1,2,3 match the figure.
COMMON = ((2, 4, 3), (3, 4, 3), (0, 2, 1))
PATTERNS = (
    COMMON + ((1, 2, 2),),
    COMMON + ((1, 3, 2),),
    COMMON + ((1, 3, 1), (1, 2, 2)),
    COMMON + ((1, 2, 1), (1, 3, 2)),
)
# Figure 1 specifies only the combined mass of all remaining subgraphs.
# The demo splits it equally between the two other drawings on both sides.
DRAWS = ((75, 25, 450, 450), (75, 225, 350, 350))


def canonical(edges):
    lookup = {tuple(sorted((u, v))): r for u, v, r in edges}
    return TYPES + min(
        tuple(lookup.get(tuple(sorted(pair)), 0) for pair in combinations(p, 2))
        for p in permutations(range(5)) if tuple(TYPES[i] for i in p) == TYPES
    )


def exact(side):
    return Counter({canonical(edges): count for edges, count in zip(PATTERNS, DRAWS[side])})


def example():
    result = {}
    for side, name in enumerate(("reference", "generated")):
        hist = exact(side)
        shared, separate = [hist[canonical(edges)] for edges in PATTERNS[:2]]
        total, highlighted = sum(hist.values()), shared + separate
        result[name] = dict(total=total, highlighted=highlighted, shared=shared,
                            within_highlighted=shared / highlighted, overall=shared / total)
    return result


def write_graph(path, side):
    lines = []
    n = 0
    for edges, freq in zip(PATTERNS, DRAWS[side]):
        for _ in range(freq):
            lines.extend(f"{n + u} {n + v} {r}" for u, v, r in edges)
            n += len(TYPES)
    labels = " ".join(map(str, TYPES * sum(DRAWS[side])))
    path.write_text(f"{n} {len(lines)}\n{labels}\n" + "\n".join(lines) + "\n")
