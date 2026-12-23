"""One synthetic realization of the selected group in Figures 1 and 2.

Each disjoint component has five nodes and is one eligible induced subgraph.
The paper specifies only the size of the selected group and the count of its
same-film pattern. The remaining components illustrate a different user type.
"""

from collections import Counter
from itertools import combinations, permutations

# Viewer, friend, two films and the cinema. The viewer always watches film 2
# (zero-based node index). The recommendation can move between films.
TYPES = (0, 1, 2, 2, 3)
OTHER_TYPES = (0, 0, 2, 2, 3)
RECOMMENDS, WATCHES, SHOWS, FRIENDS = 1, 2, 3, 4
COMMON = ((0, 1, FRIENDS), (2, 4, SHOWS), (3, 4, SHOWS), (0, 2, WATCHES))
PATTERNS = (
    COMMON + ((1, 2, RECOMMENDS),),
    COMMON + ((1, 3, RECOMMENDS),),
)
# The third drawing also has a match, but is outside the selected group.
COMPONENTS = ((TYPES, PATTERNS[0]), (TYPES, PATTERNS[1]), (OTHER_TYPES, PATTERNS[0]))
DRAWS = ((25, 50, 25), (25, 25, 50))


def canonical(edges, types=TYPES):
    lookup = {tuple(sorted((u, v))): r for u, v, r in edges}
    return types + min(
        tuple(lookup.get(tuple(sorted(pair)), 0) for pair in combinations(p, 2))
        for p in permutations(range(5))
        if tuple(types[i] for i in p) == types
    )


def exact(side):
    return Counter(
        {
            canonical(edges, types): n
            for (types, edges), n in zip(COMPONENTS, DRAWS[side])
        }
    )


def example():
    result = {}
    for side, name in enumerate(("reference", "generated")):
        hist = exact(side)
        shared, separate = [hist[canonical(edges)] for edges in PATTERNS]
        total, highlighted = sum(hist.values()), shared + separate
        result[name] = dict(
            total=total,
            highlighted=highlighted,
            shared=shared,
            other_film=separate,
            other_subgraphs=total - highlighted,
            within_highlighted=shared / highlighted,
            overall=shared / total,
        )
    return result


def write_graph(path, side):
    lines, labels = [], []
    for (types, edges), freq in zip(COMPONENTS, DRAWS[side]):
        for _ in range(freq):
            n = len(labels)
            lines.extend(f"{n + u} {n + v} {r}" for u, v, r in edges)
            labels.extend(types)
    path.write_text(
        f"{len(labels)} {len(lines)}\n"
        + " ".join(map(str, labels))
        + "\n"
        + "\n".join(lines)
        + "\n",
        encoding="utf-8",
    )
