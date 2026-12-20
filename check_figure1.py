"""Recompute the film illustration. No external data or third-party packages required."""
from collections import Counter
from itertools import combinations
from math import isclose, log2
from cord.forms import form
from figure1 import (PATTERNS, DRAWS, TYPES, RECOMMENDS, WATCHES, GENRE, FOLLOWS,
                     canonical, exact, example)


def layer(edges, r):
    return canonical([e for e in edges if e[-1] == r])


def layer_distribution(side, r):
    result = Counter()
    for edges, n in zip(PATTERNS, DRAWS[side]):
        result[layer(edges, r)] += n
    return result


def connected(edges):
    seen = {0}
    for _ in range(4):
        for u, v, _ in edges:
            if u in seen or v in seen:
                seen.update((u, v))
    return len(seen) == 5


def check_eligible(edges):
    assert len({tuple(sorted((u, v))) for u, v, _ in edges}) == len(edges)
    assert all(0 <= u < v < 5 for u, v, r in edges)
    assert len({r for u, v, r in edges}) >= 2
    assert connected(edges)


def js(p, q):
    return sum((x * log2(2*x / (x+y)) + y * log2(2*y / (x+y))) / 2
               for x, y in zip(p, q))

def tree_count(edges):
    # Each connected four-edge subset on five vertices is a spanning tree.
    return sum(connected(subset) for subset in combinations(edges, 4))


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so that assertions are active.")
    assert (TYPES[0] != TYPES[1] and TYPES[2] == TYPES[3] and len(set(TYPES)) == 4)
    assert [tree_count(e) for e in PATTERNS[:2]] == [3, 5]
    for pattern in PATTERNS:
        check_eligible(pattern)
    for relation in (RECOMMENDS, WATCHES, GENRE, FOLLOWS):
        assert layer(PATTERNS[0], relation) == layer(PATTERNS[1], relation)
        assert layer_distribution(0, relation) == layer_distribution(1, relation)
    keys = [canonical(e) for e in PATTERNS]
    assert len(set(keys)) == 5
    groups = [form(k) for k in keys]
    assert groups[0] == groups[1] and len(set(groups)) == 4
    # Enumerate the four labeled assignments for one recommendation and one view.
    fixed = ((0, 1, FOLLOWS), (2, 4, GENRE), (3, 4, GENRE))
    assignments = [canonical(fixed + ((0, i, RECOMMENDS), (1, j, WATCHES)))
                   for i in (2, 3) for j in (2, 3)]
    assert assignments == [keys[0], keys[1], keys[1], keys[0]]
    for side, (expected, share) in enumerate(((100, 0.75), (300, 0.25))):
        hist = exact(side)
        assert sum(hist.values()) == 1000
        assert hist[keys[0]] == 75
        assert hist[keys[0]] + hist[keys[1]] == expected
        assert hist[keys[0]] / expected == share
    p, q = [[x/1000 for x in counts] for counts in DRAWS]
    b = js([sum(p[:2]), *p[2:]], [sum(q[:2]), *q[2:]])
    j = js(p, q)
    c = j - b
    # The other groups have unique alignments and therefore contribute no C.
    assert isclose(c, 0.028631175693166477, rel_tol=0, abs_tol=1e-14)
    assert isclose(js([0.75, 0.25], [0.25, 0.75]), 0.18872187554086717, abs_tol=1e-14)
    print('Figure 1 verified: 75/100 and 75/300, both 75/1,000 overall. Spanning trees: 3 and 5.')
    print('Four layer comparisons match. Four assignments give two types in one group.')
    print(example())
    print('One illustrative completion of the other subgraphs:', dict(B=b, C=c, J=j))


if __name__ == "__main__":
    main()
