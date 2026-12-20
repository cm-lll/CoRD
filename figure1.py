"""One possible set of two graphs illustrating the film example in Fig. 1.

Each connected component has exactly five nodes. These components are the
only eligible sets. Only the first two type counts and the combined mass of
all other types are specified by the diagram.
"""
from collections import Counter
from itertools import combinations, permutations

# 0 = critic, 1 = user, 2 and 3 = films, 4 = genre (node indices).
TYPES = (0, 1, 2, 2, 3)
# Relation codes for these undirected simple graphs.
RECOMMENDS, WATCHES, GENRE, FOLLOWS = 1, 2, 3, 4
COMMON = ((0, 1, FOLLOWS), (2, 4, GENRE), (3, 4, GENRE), (0, 2, RECOMMENDS))
PATTERNS = (
    COMMON + ((1, 2, WATCHES),),                        # User watches A.
    COMMON + ((1, 3, WATCHES),),                        # User watches B.
    COMMON + ((0, 3, RECOMMENDS), (1, 2, WATCHES)),     # Both recommended, one watched.
    COMMON,                                             # One recommended, neither watched.
    COMMON + ((0, 3, RECOMMENDS),),                     # Both recommended, neither watched.
)
DRAWS = ((75, 25, 300, 400, 200), (75, 225, 100, 200, 400))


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
                            other_film=separate, other_subgraphs=total - highlighted,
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
