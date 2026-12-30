"""Verify Figure A2 against the archived observations, then optionally export or plot."""

import argparse
import gzip
import hashlib
import json
import sys
import tempfile
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

repo = Path(__file__).resolve().parents[1]
archive = repo / "review/CoRD-review-replay.zip"
digest = "b0513cf7f0d0329098222e15b6af95a0c86ea2de045cb324f387f6b5614f0d9d"
methods = ["CoRD", "Direct", "Half", "Adaptive", "Joint", "typed-PGD"]
sys.path.insert(0, str(repo))
from analysis.kernel_fit import log_score


def load_methods():
    # Load the original smoothing code and its compatible forms module.
    # The public estimator imports this same module for canonical grouping.
    if hashlib.sha256(archive.read_bytes()).hexdigest() != digest:
        raise ValueError("Unexpected frequency archive")
    with tempfile.TemporaryDirectory() as tmp:
        with (
            ZipFile(archive) as top,
            ZipFile(
                BytesIO(top.read("frozen/archives/CoRD-frequency-replay.zip"))
            ) as src,
        ):
            for name in ["model.py", "forms.py"]:
                Path(tmp, name).write_bytes(
                    src.read("CoRD-frequency-replay/src/" + name)
                )
        sys.path[:0] = [tmp, str(repo / "cord")]
        try:
            import estimator
            import forms
            import model

            return forms, model, estimator
        finally:
            del sys.path[:2]


def accuracy(d):
    """Percentage of correctly ordered pairs with half credit for ties."""
    return 100 * ((d > 1e-12).astype(float) + 0.5 * (d.abs() <= 1e-12)).mean()


def joint(inputs, estimator):
    # Same total correction as src/flat_check.py. Pool complete subgraph types.
    keys = sorted(inputs[0].keys() | inputs[1].keys())
    a, b = [np.array([u.get(k, 0) for k in keys]) for u in inputs]
    n = a.sum()
    assert b.sum() == n
    p, q = a / n, b / n
    val = estimator.llr(p, q, 0.5).sum()
    g = estimator.penalties(2 * n)
    adj = ((g[a] + g[b] - g[a + b]).sum() - np.sum(p * b / (a + b))) / (
        2 * n * estimator.LN2
    )
    m = np.full_like(a, n)
    null = estimator.null_cost(a, b, m, m, np.full(len(a), 0.5), np.ones(len(a))).sum()
    return estimator.combine(val, null, adj)["new"]


def permutation():
    """Rescore the three saved folds at each rate. Average errors after taking absolute values."""
    forms, model, estimator = load_methods()
    t = (
        pd.read_csv(repo / "experiments/controlled.csv.gz")
        .query("control=='perm'")
        .set_index(["bank", "ref", "rep", "level"])
        .sort_index()
    )
    assert len(t) == 756 and t.index.is_unique
    rs = []
    for f in sorted((repo / "experiments/permutations").glob("*.npz")):
        with np.load(f, allow_pickle=False) as stored:
            z = dict(stored)
        with gzip.open(f.with_suffix(".json.gz"), "rt") as handle:
            trials = json.load(handle)
        for i, (r, p, l, _) in enumerate(trials):
            a = t.loc[f.stem, r, p, l]
            sl = slice(*z["ptr"][i : i + 2])
            ct = z["counts"][:, :, sl]
            keys = [tuple(map(int, k.split(","))) for k in z["keys"][z["idx"][sl]]]
            assert (ct.sum(axis=2) == 8192).all()
            d = {}
            ix = np.array([d.setdefault(forms.form(k), len(d)) for k in keys])
            j, b, c, _ = log_score(ct, z["prob"][:, sl], ix)
            inputs = [{k: int(n) for k, n in zip(keys, u) if n} for u in ct.sum(0)]
            est = estimator.estimate(*inputs)
            assert abs(j - a["typed-PGD"]) < 1e-10 and abs(est["J"] - a.CoRD) < 1e-10
            sm = model.estimate(*inputs)["obs"]
            u = est["B"]["raw"]
            assert abs(sm["direct"] - est["obs"]["raw"]) < 1e-10
            jt = joint(inputs, estimator)
            jb = min(jt, est["B"]["new"])
            for m, j0, b0, c0 in [
                ("Half", u + sm["half"], u, sm["half"]),
                ("Adaptive", u + sm["adaptive"], u, sm["adaptive"]),
                ("Joint", jt, jb, jt - jb),
                (
                    "Direct",
                    est["B"]["raw"] + est["obs"]["raw"],
                    est["B"]["raw"],
                    est["obs"]["raw"],
                ),
                ("CoRD", est["J"], est["B"]["new"], est["obs"]["new"]),
                ("typed-PGD", j, b, c),
            ]:
                rs.append(
                    [
                        f.stem,
                        r,
                        p,
                        l,
                        m,
                        j0,
                        a.J,
                        abs(j0 - a.J),
                        abs(b0 - a.B),
                        abs(c0 - a.C),
                    ]
                )
    x = pd.DataFrame(
        rs,
        columns=[
            "bank",
            "ref",
            "rep",
            "level",
            "method",
            "score",
            "target",
            "J",
            "B",
            "C",
        ],
    )
    assert len(x) == 4536

    report = []
    for scope, y in [("all", x), ("5-6", x[x.ref >= 5])]:
        for m, u in y.groupby("method"):
            v = u.set_index(["bank", "ref", "rep", "level"]).sort_index()
            base = v.xs(0, level="level")
            for l, q in v.groupby(level="level"):
                q = q.droplevel("level")
                assert q.index.equals(base.index) and len(q) == (
                    126 if scope == "all" else 42
                )
                report.append(
                    dict(
                        refs=scope,
                        rate_pct=l,
                        method=m,
                        n=len(q),
                        mean_exact_J_bits=q.target.mean(),
                        mean_score_J_bits=q.score.mean(),
                        **{"mae_" + k + "_bits": q[k].mean() for k in "JBC"},
                        vs_zero_pct=accuracy(q.score - base.score) if l else np.nan,
                    )
                )
    return pd.DataFrame(report)


def read(top, k, sub, table):
    with ZipFile(BytesIO(top.read("frozen/archives/CoRD-" + k + ".zip"))) as z:
        return pd.read_csv(
            BytesIO(z.read("CoRD-" + sub + "/expected/" + table + ".csv.gz")),
            compression="gzip",
            float_precision="round_trip",
        )


def matched():
    """Use the saved Table 2 estimates on weak and full shifts at matched frequencies."""
    with ZipFile(archive) as top:
        raw = read(top, "frequency-replay", "frequency-replay", "reports")
        flat = read(top, "frequency-replay", "frequency-replay", "flat_rows")
        pgd = read(top, "typedPGD-same-draws", "typedPGD", "reports")
    keys = ["series", "tag", "control", "trial"]
    df = (
        raw[raw.n == 24576]
        .merge(flat, on=keys, validate="one_to_one")
        .merge(pgd[keys + ["pgdJ"]], on=keys, validate="one_to_one")
    )
    for m, c in [("Direct", "direct"), ("Half", "half"), ("Adaptive", "adaptive")]:
        df[m] = df.B_raw + df["C_" + c]
    df["CoRD"] = df.B_new + df.C_new
    df["Joint"] = df.J_flat
    df["typed-PGD"] = df.pgdJ
    rows = []
    for scope, y in [("all", df), ("5-6", df[df.block >= 5])]:
        a, b = [
            y[y.control == c].set_index(["tag", "trial"]).sort_index()
            for c in ["weak", "align"]
        ]
        assert a.index.equals(b.index) and len(a) == (1008 if scope == "all" else 336)
        for m in methods:
            d = b[m] - a[m]
            assert d.notna().all()
            rows.append(
                {
                    "refs": scope,
                    "method": m,
                    "n": len(d),
                    "correct": int((d > 1e-12).sum()),
                    "ties": int((d.abs() <= 1e-12).sum()),
                    "reversed": int((d < -1e-12).sum()),
                    "accuracy_pct": accuracy(d),
                }
            )
    return pd.DataFrame(rows)


def check_overlap(a, data):
    # Confirm that the shared methods reproduce both panels in the released Fig. 3.
    reported = pd.read_csv(repo / "figure3/paired_accuracy.csv")
    shared = reported[
        reported.bank.eq("All") & reported.method.isin(["CoRD", "typed-PGD"])
    ]
    assert len(shared) == 24
    for row in shared.itertuples():
        if row.task == "within":
            got = data.loc[
                (data.refs == row.scope) & (data.method == row.method), "accuracy_pct"
            ].item()
        else:
            got = a.loc[
                (a.refs == row.scope)
                & (a.method == row.method)
                & (a.rate_pct == row.high),
                "vs_zero_pct",
            ].item()
        assert abs(got - row.half_tie) < 1e-8
    print(
        "CoRD and typed-PGD agree with both panels of Fig. 3 for both reference subsets."
    )


def main():
    if not __debug__:
        raise SystemExit("Enable Python assertions for numerical checks.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Export results to a new directory")
    parser.add_argument("--plot", action="store_true", help="Render PDF, PNG and SVG")
    args = parser.parse_args()
    if args.plot and not args.out:
        parser.error("--plot requires --out")
    if args.out and args.out.exists():
        parser.error("Choose a new output directory")
    data = {"permutation": permutation(), "matched": matched()}
    check_overlap(data["permutation"], data["matched"])
    for name, frame in data.items():
        frozen = pd.read_csv(
            repo / "figure_a2" / (name + ".csv"), float_precision="round_trip"
        )
        pd.testing.assert_frame_equal(frame, frozen, rtol=1e-9, atol=1e-12)
    print(
        "Figure A2 verified: 756 permutation trials, 1008 matched pairs, 6 methods, 2 reference subsets."
    )
    if args.out:
        args.out.mkdir(parents=True)
        for name, frame in data.items():
            frame.to_csv(args.out / (name + ".csv"), index=False)
        if args.plot:
            from analysis.plot_figure_a2 import render

            render(args.out, args.out)


if __name__ == "__main__":
    main()
