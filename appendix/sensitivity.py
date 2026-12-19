"""Recompute the dataset influence checks for Section 4.2 and Appendix B."""
from pathlib import Path

import numpy as np
import pandas as pd


def by_dataset(frame):
    if len(frame) != 1008 or frame.duplicated(["tag", "trial"]).any():
        raise ValueError("Expected 336 graph pairs and three trials per pair.")
    sizes = frame.groupby(["bank", "block"]).size()
    if len(sizes) != 42 or not sizes.eq(24).all():
        raise ValueError("Each dataset needs six references with 24 records each.")
    frame = frame.copy()
    frame["J_direct"] = frame.B_raw + frame.C_direct
    frame["J_half"] = frame.B_raw + frame.C_half
    for first in (1, 4, 5):
        panel = frame[frame.block >= first]
        for target in ("C", "J"):
            methods = {"Typed-PGD": "pgd" + target, "Direct": target + "_direct",
                       "Half-count": target + "_half", "Joint": target + "_flat",
                       "CoRD": "cord" + target}
            errors = panel[list(methods.values())].sub(panel[target], axis=0).abs()
            grouped = errors.groupby([panel.bank, panel.block]).mean()
            means = grouped.groupby(level=0).mean()
            assert len(means) == 7 and grouped.shape[0] == 7 * (7 - first)
            yield first, target, means.rename(columns={v: k for k, v in methods.items()})


def summary(frame):
    rows = []
    for first, target, errors in by_dataset(frame):
        for baseline in errors.columns.drop("CoRD"):
            for exclude in ["None", *errors.index]:
                data = errors if exclude == "None" else errors.drop(index=exclude)
                base, cord = data[[baseline, "CoRD"]].mean()
                rows.append([f"{first}-6", target, baseline, exclude, len(data),
                             int((data[baseline] > data.CoRD).sum()), base, cord,
                             100 * (base - cord) / base])
    return pd.DataFrame(rows, columns=["references", "target", "baseline",
                        "excluded", "datasets", "wins", "baseline_mae_bits",
                        "cord_mae_bits", "reduction_percent"])


def verify(frame, reference):
    table = summary(frame)
    pd.testing.assert_frame_equal(table, reference, rtol=1e-10, atol=1e-13)
    for first, target, errors in by_dataset(frame):
        if first == 5 and target == "C":
            diff = errors.Direct - errors.CoRD
            share = 100 * diff["LastFM"] / diff.sum()
            print(f"References 5-6, C vs direct. Last.fm contributes {share:.2f}% "
                  f"({diff['LastFM']:.7f} / {diff.sum():.7f} bits summed across datasets).")
        if first in (1, 5) and target == "C":
            subset = table[(table.references == f"{first}-6") &
                           (table.target == target) & (table.baseline == "Direct")]
            omit = subset[subset.excluded != "None"].reduction_percent
            print(f"References {first}-6, C vs direct. Omitting each dataset gives "
                  f"{omit.min():.2f}% to {omit.max():.2f}% lower MAE.")
    print("All 192 sensitivity rows agree.")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    frame = pd.read_csv(root / "observations/main.csv", float_precision="round_trip")
    reference = pd.read_csv(root / "expected/sensitivity.csv", keep_default_na=False,
                            float_precision="round_trip")
    verify(frame, reference)
