"""Recompute paired accuracy and reference-block ranges for both panels of Figure 3."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .external import DATA, read

root = DATA.parent / "figure3"
native = ["CoRD", "typed-PGD", "Typed GIN-MMD", "Spectral-MMD", "Orbit-MMD", "GIN-FD"]
levels = [10, 30, 50, 70, 100]


def blocks(d):
    for label, x in [("5-6", d[d.ref >= 5]), ("all", d)]:
        yield label, "All", x
        for bank, group in x.groupby("bank"):
            yield label, bank, group


def response(x):
    assert np.allclose(x.J, x.B + x.C, rtol=0, atol=1e-12) and len(x) == 2772
    keys = native + ["PGD_signed"]
    p = x[x.control == "perm"].set_index(["bank", "ref", "rep", "level"]).sort_index()
    low = p.xs(0, level="level")
    assert len(p) == 756 and not p.index.has_duplicates and (low.J == 0).all()
    comparisons = [("vs_zero", 0, l, low, p.xs(l, level="level")) for l in levels]

    def fixed(c):
        a = x[x.control == c].set_index(["bank", "ref", "tag", "rep"]).sort_index()
        assert len(a) == 1008 and not a.index.has_duplicates and (a.B == 0).all()
        return a

    weak, full = fixed("weak"), fixed("align")
    assert (full.J > weak.J).all()
    comparisons.append(("within", 25, 100, weak, full))
    rng = np.random.default_rng(25122026)
    weights = (
        np.hstack([rng.multinomial(6, [1 / 6] * 6, 20000) for _ in range(7)]) / 42.0
    )
    rows = []
    intervals = []
    for task, l, h, a, b in comparisons:
        assert a.index.equals(b.index)
        dif = b[keys] - a[keys]
        assert dif.notna().all().all()
        credit = (dif.gt(1e-12).astype(float) + 0.5 * dif.abs().le(1e-12)).reset_index()
        for scope, bank, y in blocks(credit):
            for m in keys:
                rows.append(
                    dict(
                        scope=scope,
                        bank=bank,
                        task=task,
                        low=l,
                        high=h,
                        method=m,
                        n=len(y),
                        higher=(y[m] == 1).sum(),
                        tied=(y[m] == 0.5).sum(),
                        lower=(y[m] == 0).sum(),
                        half_tie=y[m].mean() * 100,
                    )
                )
        means = credit.groupby(["bank", "ref"])[keys].mean() * 100
        delta = -means.sub(means.CoRD, axis=0)
        rngs = np.quantile(weights @ delta.to_numpy(), [0.025, 0.975], axis=0)
        for i, m in enumerate(keys):
            intervals.append(
                dict(
                    task=task,
                    low=l,
                    high=h,
                    method=m,
                    CoRD_minus_method_pp=delta[m].mean(),
                    lo=rngs[0, i],
                    hi=rngs[1, i],
                )
            )

    return {
        "paired_accuracy": pd.DataFrame(rows),
        "paired_gaps": pd.DataFrame(intervals),
    }


def verify(x):
    frames = response(x)
    for name, data in frames.items():
        pd.testing.assert_frame_equal(
            data, read(root / (name + ".csv")), check_dtype=False, atol=1e-9, rtol=0
        )
    z = x[x.control == "perm"].pivot(
        index=["bank", "ref", "rep"], columns="level", values="J"
    )
    assert z.columns.tolist() == [0, *levels] and z.shape == (126, 6)
    assert (np.diff(z.to_numpy(), axis=1) < -1e-12).any(axis=1).sum() == 86
    assert (z[10].abs() < 1e-12).sum() == 1
    a = x[x.control == "perm"].set_index(["bank", "ref", "rep", "level"])
    u = a.xs(10, level="level")
    v = a.xs(0, level="level")
    delta = (u[["CoRD", "typed-PGD"]] - v[["CoRD", "typed-PGD"]]).loc[u.J > 1e-12]
    corrected = (
        100 * (delta.gt(1e-12).astype(float) + 0.5 * delta.abs().le(1e-12)).mean()
    )
    print(
        "Figure 3 verified: 126 paths x 5 rates vs zero, 1008 strong/weak pairs, all ranks and paired ranges."
    )
    print("10% excluding one unchanged pair:", corrected.round(2).to_dict())
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    frames = verify(read(DATA / "controlled.csv.gz"))
    args.out.mkdir(parents=True, exist_ok=False)
    for name, data in frames.items():
        data.to_csv(args.out / (name + ".csv"), index=False)
    if args.plot:
        from .plot_figure3 import render

        render(frames["paired_accuracy"], args.out)


if __name__ == "__main__":
    main()
