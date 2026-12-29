"""Recompute the film illustration. No external data or third-party packages required."""

from fractions import Fraction
from itertools import combinations
from math import isclose, log2
from cord.forms import form
from figure1 import (
    PATTERNS,
    DRAWS,
    TYPES,
    RECOMMENDS,
    WATCHES,
    SHOWS,
    FRIENDS,
    COMPONENTS,
    canonical,
    exact,
)


def layer(edges, r):
    return canonical([e for e in edges if e[-1] == r])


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
    return sum(
        (x * log2(2 * x / (x + y)) + y * log2(2 * y / (x + y))) / 2
        for x, y in zip(p, q)
    )


def tree_count(edges):
    # Each connected four-edge subset on five vertices is a spanning tree.
    return sum(connected(subset) for subset in combinations(edges, 4))


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so that assertions are active.")
    assert TYPES[0] != TYPES[1] and TYPES[2] == TYPES[3] and len(set(TYPES)) == 4
    assert [tree_count(e) for e in PATTERNS[:2]] == [3, 5]
    for _, pattern in COMPONENTS:
        check_eligible(pattern)
    for relation in (RECOMMENDS, WATCHES, SHOWS, FRIENDS):
        assert layer(PATTERNS[0], relation) == layer(PATTERNS[1], relation)
    keys = [canonical(edges, types) for types, edges in COMPONENTS]
    assert len(set(keys)) == 3
    groups = [form(k) for k in keys]
    assert groups[0] == groups[1] != groups[2]
    for side, (group_share, within) in enumerate(
        ((Fraction(3, 4), Fraction(1, 3)), (Fraction(1, 2), Fraction(1, 2)))
    ):
        hist = exact(side)
        # Compare the synthetic census with the four equal units in each row.
        units = (1, 2, 1) if side == 0 else (1, 1, 2)
        for counts in (tuple(hist[k] for k in keys), units):
            total = sum(counts)
            selected = counts[0] + counts[1]
            assert Fraction(selected, total) == group_share
            assert Fraction(counts[0], selected) == within
            assert Fraction(counts[0], total) == group_share * within == Fraction(1, 4)
    p, q = [[x / sum(counts) for x in counts] for counts in DRAWS]

    b = js([sum(p[:2]), p[2]], [sum(q[:2]), q[2]])
    j = js(p, q)
    # Only the selected group has more than one observed alignment.
    w = (sum(p[:2]) + sum(q[:2])) / 2
    pi = sum(p[:2]) / (2 * w)
    assert w == 0.625 and pi == 0.6

    def entropy(x):
        return -x * log2(x) - (1 - x) * log2(1 - x)

    c = w * (
        entropy(pi / 3 + (1 - pi) / 2) - pi * entropy(1 / 3) - (1 - pi) * entropy(1 / 2)
    )
    assert isclose(j, b + c, rel_tol=0, abs_tol=1e-14)
    print("Figure 1 verified: selected group 75% vs 50%, same film within group "
          "1/3 vs 1/2, highlighted pattern 25% in both samples (Figure 2).")
    print("Both selected patterns match in all four layers. Spanning trees: 3 and 5.")

    print("Illustrative completion in bits:", dict(B=b, C=c, J=j))


if __name__ == "__main__":
    main()
