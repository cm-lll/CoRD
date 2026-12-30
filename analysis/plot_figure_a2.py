"""Render the post hoc comparison from exactly the entries in the two CSVs."""

import argparse
import csv
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle


def render(source, out):
    def load(name):
        with (source / name).open(encoding="utf-8-sig") as f:
            return [x for x in csv.DictReader(f) if x["refs"] == "all"]

    perm = {(x["method"], int(x["rate_pct"])): x for x in load("permutation.csv")}
    matched = {x["method"]: float(x["accuracy_pct"]) for x in load("matched.csv")}
    methods = ["typed-PGD", "Direct", "Half", "Adaptive", "Joint", "CoRD"]
    rates = [0, 10, 30, 50, 70, 100]
    mpl.rcParams.update(
        {
            "font.family": "Liberation Sans",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "mathtext.fontset": "stix",
            "svg.hashsalt": "cord-check",
        }
    )
    fig = plt.figure(figsize=(9.4, 8.44))
    a = fig.add_axes([0, 0, 1, 1])
    a.axis("off")
    a.set_xlim(0, 100)
    a.set_ylim(28.45, 0)
    ink = "#132b3e"
    muted = "#37536a"

    def text(x, y, s, sz=15, c=ink, b=False, ha="center"):
        a.text(
            x,
            y,
            s,
            fontsize=sz,
            color=c,
            ha=ha,
            va="center",
            weight="bold" if b else "normal",
        )

    for idx, (title, target, unit) in enumerate(
        [
            ("(a)  Paired accuracy", "vs_zero_pct", "%   ·   higher is better"),
            (
                "(b)  Total divergence  $J$",
                "mae_J_bits",
                r"MAE  ($10^{-6}$ bits)   ·   lower is better",
            ),
            (
                "(c)  Within-group component  $C$",
                "mae_C_bits",
                r"MAE  ($10^{-6}$ bits)   ·   lower is better",
            ),
        ]
    ):
        acc = idx == 0
        y = idx * 9.70
        text(0.3, y + 0.53, title, 17, ink, True, "left")
        text(99.65, y + 0.53, unit, 14, muted, False, "right")
        cols = (rates[1:] + ["Matched"]) if acc else rates
        values = np.array(
            [
                [
                    matched[m]
                    if r == "Matched"
                    else float(perm[m, r][target]) * (1 if acc else 1e6)
                    for r in cols
                ]
                for m in methods
            ]
        )
        text(0.4, y + 1.85, "Method", 14, muted, True, "left")
        for j, col in enumerate(cols):
            x = 16.3 + 13.93 * j + (0.65 if col == "Matched" else 0)
            text(
                x + 6.85,
                y + 1.85,
                col if isinstance(col, str) else f"{col}%",
                14,
                muted,
                True,
            )
            for i, z in enumerate(values[:, j]):
                v = (z - 80) / 20 if acc else z / values.max()
                fill = 1 - (1 - np.array(to_rgb("#83cabb" if acc else "#83b4db"))) * (
                    0.06 + 0.86 * v
                )
                best = z == (max(values[:, j]) if acc else min(values[:, j]))
                top = y + 2.45 + i * 1.066
                a.add_patch(
                    Rectangle(
                        (x, top),
                        13.67 if col != "Matched" else 13.0,
                        1.01,
                        color=fill,
                        lw=0,
                    )
                )
                text(
                    x + (6.5 if col == "Matched" else 6.85),
                    top + 0.51,
                    f"{z:.2f}" if acc else f"{z:.1f}",
                    14.7,
                    ink,
                    best,
                )
        for i, m in enumerate(methods):
            text(0.4, y + 2.96 + i * 1.066, m, 14.8, ink, False, "left")
        a.hlines([y + 1.17, y + 8.85], 0.25, 99.7, color=muted, linewidth=0.85)
        if acc:
            a.vlines(86.23, y + 1.38, y + 8.82, color=muted, lw=0.85)
    fig.savefig(
        out / "SensitivityChecks.pdf", metadata={"CreationDate": None, "ModDate": None}
    )
    fig.savefig(out / "SensitivityChecks.svg", metadata={"Date": None})
    fig.savefig(out / "SensitivityChecks.png", dpi=106)

    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    render(Path(__file__).resolve().parents[1] / "figure_a2", args.out)
