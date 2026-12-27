"""Reorder the nodes of a single layer on an input graph with typed vertices."""

import numpy as np

RATES = (0, 10, 30, 50, 70, 100)


def reorder(types, schema, edges, labels, seed, rate):
    """Return a copy, forward permutation and layer. Node and layer IDs start at zero.

    seed is (dataset index, reference number, replicate index). Provide the
    same original graph and seed at every rate to nest the selected nodes.
    """
    if rate not in RATES:
        raise ValueError("Unknown permutation rate")
    layer = int(np.argmax(np.bincount(labels)))
    order = np.arange(len(types))
    for typ in np.unique(schema[layer]):
        rng = np.random.default_rng([20261224, 9817, *seed, int(typ), 1])
        ids = rng.permutation(np.flatnonzero(types == typ))
        k = (len(ids) * rate + 50) // 100
        if k < 2:
            continue
        while True:
            deranged = np.argsort(rng.random(len(ids))[:k])
            if (deranged != np.arange(k)).all():
                break
        order[ids[:k]] = ids[deranged]
    z = edges.copy()
    active = labels == layer
    z[active] = order[edges[active]]
    assert np.array_equal(types[order], types)
    assert np.array_equal(np.sort(order), np.arange(len(types)))
    assert np.array_equal(edges[~active], z[~active])
    assert np.array_equal(np.argsort(order)[z[active]], edges[active])
    return z, order, layer
