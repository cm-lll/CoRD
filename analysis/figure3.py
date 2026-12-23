"""Recompute the two panels of Figure 3 from the frozen trials."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .check_sensitivity import ablations, read_scores

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = {
    "Generated": "Generated graphs",
    "References 5--6": "References 5–6",
    "Fresh samples": "Fresh samples",
    "Same graph": "Same graph",
    "Groups only": "Across groups only",
    "Alignment": "Within groups only",
    "Weak alignment": "Weak within-group shift",
}


def reduction(error, baseline):
    if not np.all(np.asarray(baseline) > 0):
        raise ValueError("A percentage reduction requires a positive baseline MAE")
    return 100 * (1 - error / baseline)


def compute(d):
    """Keep unrounded errors in 1e-6 bits until the plot labels are formatted."""
    observed = d[(d.control == "real") & d.family.isin(["bcm", "cp", "rescal", "vae"])]
    a = pd.DataFrame(
        index=pd.Index(["Neither", "C only", "B only", "Both"], name="Correction")
    )
    # Panel (a) compares each treatment to counting on the very same samples.
    for series, name in [("archive", "original"), ("fresh", "fresh")]:
        h = observed[observed.series == series]
        assert len(h) == 1008 and h.tag.nunique() == 336
        assert (h.groupby("tag").size() == 3).all()
        for row in a.index:
            b = h.B_new if row in ("B only", "Both") else h.B_raw
            c = h.C_new if row in ("C only", "Both") else h.C_direct
            a.loc[row, "C_" + name] = (c - h.C).abs().mean() * 1e6
            a.loc[row, "J_" + name] = (b + c - h.J).abs().mean() * 1e6
    for key in list(a.columns):
        a[key + "_reduction_pct"] = reduction(a[key], a.loc["Neither", key])

    # Panel (b) keeps B fixed. The two points have different denominators.
    variants = ablations(d)
    b = variants.loc[list(SETTINGS), ["C_pooled", "C_unpooled", "C_new"]].copy()
    b.index = pd.Index(SETTINGS.values(), name="Setting")
    b.columns = ["R0", "R1", "CoRD"]
    for key in ("R0", "R1"):
        b[key + "_reduction_pct"] = reduction(b.CoRD, b[key])
    return {"separate": a, "adaptive": b}


def verify(d):
    panels = compute(d)
    for name, data in panels.items():
        expected = pd.read_csv(
            ROOT / "figure3" / (name + ".csv"),
            index_col=0,
            float_precision="round_trip",
        )
        pd.testing.assert_frame_equal(
            data, expected, check_exact=False, atol=1e-8, rtol=0
        )
    print("Figure 3 verified: 37 MAEs, 12 bars and 14 points (7 paired settings).")
    return panels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, required=True, help="New directory for the CSV files."
    )
    parser.add_argument(
        "--plot", action="store_true", help="Also render PDF and SVG using Matplotlib."
    )
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Run with Python assertions enabled.")
    _, trials = read_scores(ROOT)
    panels = verify(trials)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, data in panels.items():
        data.to_csv(args.out / (name + ".csv"))
    if args.plot:
        from .plot_figure3 import render

        render(panels["separate"], panels["adaptive"], args.out)


if __name__ == "__main__":
    main()
