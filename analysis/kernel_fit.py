"""Multiplicity-weighted kernel logistic regression with an unpenalized intercept.

Newton steps operate on distinct rows. The banded variant is the same problem
when cross-group kernel entries vanish and group labels are sorted.
"""

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solveh_banded
from scipy.spatial.distance import cdist
from scipy.special import expit


def newton(K, ct, C):
    u, v = ct.astype(float)
    t = (u + v) > 0
    y = u[t]
    n = (u + v)[t]
    A = K[np.ix_(t, t)]
    beta = np.zeros(len(n))
    inter = 0.0
    z = np.zeros(len(n))
    loss = n.sum() * np.log(2.0)

    def val(b, i):
        h = A @ b
        r = h + i
        return np.logaddexp(0, r) @ n - y @ r + 0.5 * (b @ h) / C, r

    for step in range(51):
        p = expit(z)
        r = C * (y - n * p)
        grad = max(np.max(abs(beta - r)), abs(r.sum()))
        if grad < 1e-7:
            break
        w = C * n * np.maximum(p * (1 - p), 1e-14)
        M = A.copy(order="F")
        M.flat[:: len(n) + 1] += 1 / w
        b, aux = cho_solve(
            cho_factor(M, overwrite_a=True, check_finite=False),
            np.column_stack((z + r / w, np.ones(len(n)))),
            check_finite=False,
        ).T
        i = b.sum() / aux.sum()
        b = b - i * aux
        for h in range(28):
            ll, z = val(b, i)
            if ll <= loss + 1e-10:
                break
            b = (b + beta) * 0.5
            i = (i + inter) * 0.5
        beta, inter, loss = b, i, ll
    if grad > 1e-5:
        raise ValueError((grad, step, loss))
    out = np.full(len(u), inter)
    out[t] = z
    if not t.all():
        out[~t] += K[np.ix_(~t, t)] @ beta
    return expit(out), step, grad


def linear(A, ct, C):
    u, v = ct.astype(float)
    n = u + v
    t = n > 0
    F = np.column_stack((A, np.ones(len(n))))
    x = F[t]
    y = u[t]
    n = n[t]
    beta = np.zeros(F.shape[1])
    loss = n.sum() * np.log(2.0)
    for step in range(61):
        p = expit(x @ beta)
        g = x.T @ (n * p - y)
        g[:-1] += beta[:-1] / C
        grad = abs(g).max()
        if grad < 1e-7:
            break
        H = (x.T * (n * p * (1 - p))) @ x
        H.flat[:: len(H) + 1] += 1 / C
        H[-1, -1] -= 1 / C
        delta = cho_solve(cho_factor(H, check_finite=False), g, check_finite=False)
        for h in range(32):
            b = beta - delta
            z = x @ b
            ll = n @ np.logaddexp(z, 0) - y @ z + 0.5 * (b[:-1] @ b[:-1]) / C
            if ll <= loss + 1.0e-10:
                break
            delta *= 0.5
        beta = b
        loss = ll
    if grad > 1.0e-4:
        raise ValueError((grad, step, loss))
    return expit(F @ beta), step, grad


bw = (0.1, 0.5, 1.0, 2.0, 5.0, 10.0)


def band_kernel(F, weights, ids):
    mu = (weights @ F) / weights.sum()
    sq = 2 * (weights @ np.sum((F - mu) ** 2, axis=1)) / weights.sum()
    if sq <= 0 or np.count_nonzero(weights) == 1:
        sq = 1.0
    ix, g = ids
    X = F[ix]
    width = int(np.bincount(g).max())
    K = np.zeros((width, len(g)))
    K[0] = 1
    for l in range(1, width):
        q = np.where(g[:-l] == g[l:])[0]
        ds = -np.sum((X[q] - X[q + l]) ** 2, axis=1) * (0.5 / sq)
        K[l, q] = sum(np.exp(ds / (a * a)) for a in bw) / len(bw)
    return K


def mult(K, y):
    a = K[0] * y
    for i in range(1, len(K)):
        a[i:] += K[i, :-i] * y[:-i]
        a[:-i] += K[i, :-i] * y[i:]
    return a


def band_fit(K, ct):
    # Same Newton system as newton with C=1. Inactive coordinates
    # have zero coefficients but retain their test-time kernel prediction.
    u, v = ct.astype(float)
    n = u + v
    beta = np.zeros(len(n))
    z = beta.copy()
    loss = n.sum() * np.log(2.0)
    active = n > 0
    prev = 0.0
    K0 = K.copy()
    for i in range(1, len(K)):
        K0[i, :-i] *= active[i:] & active[:-i]
    for step in range(51):
        p = expit(z)
        r = u - n * p
        grad = max(abs(beta - r).max(), abs(r.sum()))
        if grad < 1e-7:
            break
        w = n * np.maximum(p * (1 - p), 1e-14)
        w[~active] = 1.0
        D = K0.copy()
        D[0] += 1 / w
        b, aux = solveh_banded(
            D,
            np.column_stack([z * active + r / w, active]),
            lower=True,
            check_finite=False,
        ).T
        offset = b.sum() / aux.sum()
        b = b - offset * aux
        for j in range(28):
            h = mult(K, b)
            z = h + offset
            ll = np.logaddexp(0, z) @ n - u @ z + 0.5 * (b @ h)
            if ll <= loss + 1e-10:
                break
            b = (b + beta) * 0.5
            offset *= 0.5
            if step:
                offset += 0.5 * prev
        prev = offset
        beta, loss = b, ll
    assert grad < 1e-5, (step, grad, loss)
    return expit(z), grad


def standardized(z, w):
    """Use only the real side, restricted to training folds when fitting."""
    z = z.astype(float)
    w = w.astype(float)
    n = w.sum()
    mean = w @ z / n
    centered = z - mean
    var = (w @ (centered**2) - (w @ centered) ** 2 / n) / n
    eps = np.finfo(float).eps
    scale = np.where(
        var <= n * eps * var + (n * mean * eps) ** 2, 1.0, np.sqrt(var.clip(min=0))
    )
    return centered / scale


def gram(z, weights):
    z = standardized(z, weights)
    dist = cdist(z, z, "sqeuclidean")
    p = weights / weights.sum()
    sq = p @ dist @ p
    return sum(np.exp(-dist / (2 * (sq if sq > 0 else 1.0) * a * a)) for a in bw) / len(
        bw
    )


def log_score(ct, q, group):
    """One held-out probability of a real draw for each observation."""
    assert np.array_equal(np.isfinite(q), ct.sum(1) > 0)
    z = np.nan_to_num(q)
    assert z.min() >= 0 and z.max() <= 1
    _, ix = np.unique(group, return_inverse=True)
    p, n = ct[:, 0, :].astype(float), ct[:, 1, :].astype(float)
    w = p + n
    mixed = np.bincount(ix, weights=(w * z).sum(0)) / np.bincount(ix, weights=w.sum(0))

    def val(s):
        return (
            1
            + (
                p * np.log2(np.clip(s, 1e-10, 1))
                + n * np.log2(np.clip(1 - s, 1e-10, 1))
            ).sum()
            / w.sum()
        )

    signed = val(z)
    j = np.clip(signed, 0, 1)
    b = np.clip(val(mixed[ix]), 0, j)
    return j, b, j - b, signed


def refit(ct, g, orbit, wl, typed):
    """Table 1. Group labels enter the Orbit kernel only."""
    out = {}
    # Collapse identical embeddings, retaining counts in every fold.
    Z, ix = np.unique(typed, axis=0, return_inverse=True)
    ix = ix.ravel()
    order = g.argsort(kind="stable")
    A = wl
    dual = A.shape[0] <= A.shape[1]
    M = (A @ A.T).toarray() if dual else A.toarray()
    pred = {
        m: np.full((3, len(g)), np.nan)
        for m in ("Orbit-KLR", "GKLR-WL", "Typed GIN-KLR")
    }
    for j, held in enumerate(ct):
        fit = ct.sum(0) - held
        keep = held.sum(0) > 0
        probs = (newton if dual else linear)(M, fit, 1.0)[0]
        pred["GKLR-WL"][j, keep] = probs[keep]
        K = band_kernel(orbit, fit[0], (order, g[order]))
        v = band_fit(K, fit[:, order])[0]
        pred["Orbit-KLR"][j, order[keep[order]]] = v[keep[order]]
        weights = np.stack([np.bincount(ix, weights=h) for h in fit])
        probs = newton(gram(Z, weights[0]), weights, 1.0)[0]
        pred["Typed GIN-KLR"][j, keep] = probs[ix[keep]]
    for name, q in pred.items():
        for t, num in zip("JBC", log_score(ct, q, g)):
            out[name + "_" + t] = num
    return out
