"""Refit the three Table 1 kernels and recompute the six scores in Figure 3."""

import gzip
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from scipy.spatial.distance import cdist

from .kernel_fit import bw, log_score, refit, standardized

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "experiments"
BANKS = ("ACM", "DBLP", "Hetionet", "IMDB", "LastFM", "MovieLens", "PubMed")
N = 24576


def read(name):
    return pd.read_csv(name, float_precision="round_trip")


def mmd(d, x, y):
    """Maximum of six diagonal-excluded MMD squared estimates."""
    x = x / N
    y = y / N
    sq = x @ d @ y
    base = -d / (2 * (sq if sq > 0 else 1.0))
    results = []
    for a in bw:
        K = np.exp(base / (a * a))
        u = x @ K
        v = y @ K
        within = u @ x + v @ y
        results.append(within - 2 * (u @ y) + (within - 2) / (N - 1))
    return max(results)


def frechet(z, w):
    z = standardized(z, w[0])

    def moments(ct):
        mean = ct @ z / N
        A = z - mean
        cov = (A.T * ct) @ A / (N - 1)
        return mean, (cov + cov.T) / 2

    a, A = moments(w[0])
    b, B = moments(w[1])
    val, U = np.linalg.eigh(A)
    sq = U * np.sqrt(val.clip(min=0))
    M = sq.T @ B @ sq
    trace = np.sqrt(np.linalg.eigvalsh((M + M.T) * 0.5).clip(min=0)).sum()
    return max((a - b) @ (a - b) + np.trace(A) + np.trace(B) - 2 * trace, 0.0)


def native(w, pool, shapes, Z):
    v = np.stack(
        [np.bincount(shapes, weights=h, minlength=len(pool["GIN"])) for h in w]
    )
    z = standardized(Z, w[0])
    return {
        "Orbit-MMD": mmd(pool["Orbit"], *v),
        "Spectral-MMD": mmd(pool["Spectral"], *v),
        "Typed GIN-MMD": mmd(cdist(z, z, "sqeuclidean"), *w),
        "GIN-FD": frechet(pool["GIN"], v),
    }


@lru_cache(1)
def arrays(bank, inputs):
    path = DATA / "features"
    f = dict(np.load(path / (bank + ".npz"), allow_pickle=False))
    pool = dict(np.load(path / "topology.npz", allow_pickle=False))
    pool["raw"] = pool["Orbit"]
    for m in ("Orbit", "Spectral"):
        pool[m] = cdist(pool[m], pool[m], "sqeuclidean")
    wl = load_npz(path / (bank + "-WL.npz")).astype(float)
    norm = np.sqrt(np.asarray(wl.multiply(wl).sum(axis=1)).ravel())
    wl = wl.multiply((1 / norm)[:, None]).tocsr()
    d = dict(np.load(inputs / (bank + ".npz"), allow_pickle=False))
    meta = read(inputs / (bank + ".csv"))
    return f, pool, wl, d, meta


def jobspec(f, keys):
    loc = np.searchsorted(f["keys"], keys)
    assert np.array_equal(f["keys"][loc], keys)
    return loc, f["ix"][loc], f["x"][loc]


def panel(args):
    bank, inputs, start, stop = args
    f, pool, wl, d, meta = arrays(bank, inputs)
    result = []
    for i in range(start, stop):
        row = meta.iloc[i]
        if row.control not in ("real", "align", "weak"):
            continue
        sl = slice(*d["ptr"][i : i + 2])
        idx = d["idx"][sl]
        ct = d["counts"][:, :, sl]
        assert (ct.sum(2) == N // 3).all()
        loc, shape, z = jobspec(f, d["keys"][idx])
        if row.control == "real":
            g = np.unique(d["code"][idx], return_inverse=True)[1].ravel()
            vals = refit(ct, g, pool["raw"][shape], wl[loc], z)
        else:
            vals = native(ct.sum(0), pool, shape, z)
        result.append(
            dict(bank=bank, tag=row.tag, rep=row.trial, control=row.control, **vals)
        )
    return result


def regroup(counts, forms):
    return {k: sum(v.values()) for k, v in forms.cells(counts).items()}


def js(x, y):
    from scipy.special import rel_entr

    keys = list(x.keys() | y.keys())
    p, q = [np.array([d.get(k, 0) for k in keys]) / sum(d.values()) for d in (x, y)]
    m = (p + q) / 2
    return (rel_entr(p, m).sum() + rel_entr(q, m).sum()) / (2 * np.log(2.0))


def permutations(args):
    bank, inputs = args
    sys.path.insert(0, str(ROOT / "cord"))
    import estimator
    import forms

    f, pool, _, _, _ = arrays(bank, inputs)
    folder = DATA / "permutations"
    with gzip.open(folder / (bank + ".json.gz"), "rt") as fh:
        laws = json.load(fh)
    z = dict(np.load(folder / (bank + ".npz")))
    result = []
    for i, (ref, rep, level, hist) in enumerate(laws):
        seed = (BANKS.index(bank), ref, rep)
        if level == 0:
            real = hist
        # Reconstruct the exact same archived draws from aggregate laws only.
        x, y = draw_pair(real, hist, seed, level)
        cast = lambda k: tuple(map(int, k.split(",")))
        sl = slice(*z["ptr"][i : i + 2])
        keys = z["keys"][z["idx"][sl]]
        ct = z["counts"][:, :, sl]
        assert (ct.sum(2) == 8192).all()
        assert set(keys) == x.keys() | y.keys()
        for side, draws in enumerate((x, y)):
            rng = np.random.default_rng([20261224, 9817, *seed, 4, level, side])
            remaining = np.array([draws.get(k, 0) for k in keys])
            for fold in range(2):
                part = rng.multivariate_hypergeometric(remaining, N // 3)
                assert np.array_equal(part, ct[fold, side])
                remaining -= part
            assert np.array_equal(remaining, ct[2, side])
        _, shape, typed = jobspec(f, keys)
        scores = native(ct.sum(0), pool, shape, typed)
        a, b = ({cast(k): int(v) for k, v in h.items()} for h in (x, y))
        v = estimator.estimate(a, b)
        scores["CoRD"] = v["J"]
        g = {}
        groups = np.array([g.setdefault(forms.form(cast(k)), len(g)) for k in keys])
        scores["typed-PGD"], _, _, scores["PGD_signed"] = log_score(
            ct, z["prob"][:, sl], groups
        )
        # Exact distributions are used for checking targets only.
        u, vv = ({cast(k): n for k, n in d.items()} for d in (real, hist))
        J = js(u, vv)
        B = js(regroup(u, forms), regroup(vv, forms))
        result.append(
            dict(
                bank=bank,
                tag=f"{bank}-{ref}-{rep}-{level}",
                rep=rep,
                control="perm",
                J=J,
                B=B,
                C=J - B,
                **scores,
            )
        )
    return result


def draw_pair(real, hist, seed, level):
    def draw(h, *suffix):
        r = np.random.default_rng([20261224, 9817, *seed, *suffix])
        keys = sorted(h)
        p = np.array([h[k] for k in keys], float)
        return {k: n for k, n in zip(keys, r.multinomial(N, p / p.sum())) if n}

    return draw(real, 2), draw(hist, 3, level)


def recompute(inputs, workers):
    jobs = [
        (b, inputs, i, min(i + 24, 594))
        for i in range(0, 594, 24)
        for b in ("PubMed", *(n for n in BANKS if n != "PubMed"))
    ]
    with ProcessPoolExecutor(workers) as ex:
        p = list(ex.map(permutations, [(b, inputs) for b in BANKS]))
        print(
            "Rebuilt 756 permutation comparisons from type counts, embeddings and held-out probabilities.",
            flush=True,
        )
        out = list(ex.map(panel, jobs))
    frame = pd.DataFrame([z for block in p + out for z in block])
    assert len(frame) == 3780 and not frame.duplicated(["tag", "rep", "control"]).any()
    return frame


def validate(pgd, refits=None):
    """Check the two evidence panels against the original and (optionally) refitted trials."""
    from .figure3 import verify as check_figure
    from .permutation import RATES

    paths = read(DATA / "paths.csv")
    assert len(paths) == 756 and paths.bank.nunique() == 7
    for _, d in paths.groupby(["bank", "ref", "rep"]):
        assert tuple(d.level) == RATES and d.layer.nunique() == 1
        assert d.moved.iloc[0] == 0 and d.moved.is_monotonic_increasing
        assert (d.moved <= d.eligible).all() and d.edge_change.between(0, 1).all()
    gen = read(DATA / "generated.csv.gz")
    h = read(DATA / "controlled.csv.gz")
    keys = ["bank", "tag", "rep"]
    assert len(gen) == 1008 and gen.tag.nunique() == 336
    align = pgd[pgd.control.isin(["weak", "align"])].rename(
        columns={
            "trial": "rep",
            "pgdJ": "typed-PGD",
            "cordJ": "CoRD",
            "signedJ": "PGD_signed",
            "block": "ref",
        }
    )

    def check(subset, raw, cols, keys):
        actual = subset.merge(
            raw[keys + cols],
            on=keys,
            validate="1:1",
            suffixes=("", "__new"),
            sort=False,
        )
        assert len(actual) == len(subset) == len(raw)
        for col in cols:
            x = actual[col + "__new"]
            assert np.isfinite(x).all()
            # GIN-FD involves square roots of nearly singular covariance matrices.
            np.testing.assert_allclose(
                actual[col], x, atol=3e-5 if col == "GIN-FD" else 1e-9, rtol=0
            )
            actual[col] = x
        return actual[subset.columns]

    assert set(
        paths[["bank", "ref", "rep", "level"]].itertuples(index=False, name=None)
    ) == set(
        h[h.control == "perm"][["bank", "ref", "rep", "level"]].itertuples(
            index=False, name=None
        )
    )
    fixed = ["J", "B", "C", "CoRD", "typed-PGD", "PGD_signed"]
    a = check(h[h.control != "perm"], align, fixed + ["ref"], keys + ["control"])
    perm = h[h.control == "perm"].copy()
    if refits is not None:
        gen = check(
            gen,
            refits[refits.control == "real"],
            [c for c in gen if c not in keys],
            keys,
        )
        native_cols = ["Orbit-MMD", "Spectral-MMD", "Typed GIN-MMD", "GIN-FD"]
        a = check(
            a,
            refits[refits.control.isin(["weak", "align"])],
            native_cols,
            keys + ["control"],
        )
        perm = check(perm, refits[refits.control == "perm"], native_cols + fixed, keys)
        print(
            "Verified 3024 kernel classifier reports from shared folds and 2772 sets of native scores."
        )
    check_figure(pd.concat([a, perm], ignore_index=True))
    return gen.rename(columns={"rep": "trial"})
