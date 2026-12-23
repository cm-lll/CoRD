"""Render the published layout from the two computed panels."""

from matplotlib import use

use("Agg")
from matplotlib import pyplot as plt, rcParams
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
import numpy as np


@plt.rc_context()
def render(A, B, out):
    rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "cord-ablation",
            "font.family": ["Liberation Sans", "DejaVu Sans"],
            "mathtext.fontset": "stix",
            "font.size": 8.15,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "axes.linewidth": 0.6,
            "axes.labelcolor": "#171717",
            "text.color": "#101010",
            "xtick.color": "#111111",
            "ytick.color": "#111111",
            "axes.unicode_minus": True,
        }
    )
    teal = "#006f72"
    silver = "#bbc9d4"
    orange = "#ae4c0a"
    blue = "#214f78"
    light = "#d8dfe4"
    W, H = 370.61, 302
    fig = plt.figure(figsize=(W / 72, H / 72))

    def axes(x, y, w, h):
        return fig.add_axes([x / W, (H - y - h) / H, w / W, h / H])

    def t(x, y, s, fs=8.3, b="normal", ha="left", **opt):
        return fig.text(
            x / W, 1 - y / H, s, fontsize=fs, fontweight=b, ha=ha, va="center", **opt
        )

    def key(x, y, c, s):
        fig.add_artist(
            Rectangle(
                (x / W, 1 - (y + 3.1) / H),
                8 / W,
                6.2 / H,
                fc=c,
                ec="none",
                transform=fig.transFigure,
            )
        )
        t(x + 11, y, s, 7.9)

    def sym(x, y, c, m, s):
        fig.add_artist(
            Line2D(
                [x / W],
                [1 - y / H],
                ls="None",
                marker=m,
                markersize=4.3,
                markeredgewidth=0.8,
                mfc=c,
                mec=c,
                transform=fig.transFigure,
            )
        )
        t(x + 6, y, s, 8.3)

    def sep(y):
        fig.add_artist(
            Line2D(
                [0, 1], [1 - y / H] * 2, lw=0.55, c="#acb7bf", transform=fig.transFigure
            )
        )

    t(1, 6, "(a)  MAE reduction vs. direct counting", 9.15, "bold")
    key(220, 6, teal, "Original samples")
    key(302, 6, silver, "Fresh samples")
    for j, (name, title) in enumerate(
        [("C", "Within-group component $C$"), ("J", "Total local divergence $J$")]
    ):
        x0 = 26 + 176 * j
        w = 162
        ax = axes(x0, 36, w, 77)
        t(x0 + w / 2, 24.5, title, 8.7, "bold", "center")
        ax.set(ylim=(0, 50), xlim=(-0.53, 2.53))
        ax.set_yticks(
            [0, 10, 20, 30, 40, 50],
            [f"{v}%" for v in range(0, 51, 10)] if j == 0 else [],
        )
        ax.set_xticks([0, 1, 2], ["$B$ only", "$C$ only", "Both"])
        ax.tick_params(length=0, pad=3)
        ax.tick_params(axis="y", labelsize=7.6)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=light, lw=0.43)
        ax.axhline(0, color="#383f45", lw=0.65, clip_on=False, zorder=2)
        for shift, sam, c in [(-0.2, "original", teal), (0.2, "fresh", silver)]:
            d = A.loc[
                ["B only", "C only", "Both"], name + "_" + sam + "_reduction_pct"
            ].values
            xx = np.arange(3) + shift
            ax.bar(xx, d, width=0.362, color=c, edgecolor="none", zorder=2)
            for a, z in zip(xx, d):
                ax.text(
                    a,
                    z + 1.15,
                    "0" if abs(z) < 1e-8 else f"{z:.1f}",
                    fontsize=7.4,
                    ha="center",
                    va="bottom",
                    bbox=dict(pad=0.22, facecolor="white", edgecolor="none"),
                )
    sep(135)
    t(1, 147, "(b)  CoRD’s MAE reduction for $C$", 9.15, "bold")
    sym(247, 147, blue, "o", "vs. $R_{0,C}$ only")
    sym(315, 147, orange, "D", "vs. $R_{1,C}$ only")
    ax = axes(95, 160, 271, 122)
    ax.set(xlim=(-30, 95), ylim=(-0.5, 6.5))
    ax.set_xticks([-20, 0, 20, 40, 60, 80], ["−20%", "0%", "20%", "40%", "60%", "80%"])
    ax.set_yticks(np.arange(7), list(B.index[::-1]))
    ax.tick_params(length=0, pad=4, axis="x", labelsize=7.9)
    ax.tick_params(length=0, pad=5, axis="y", labelsize=8.05)
    ax.set_axisbelow(True)
    ax.grid(axis="x", lw=0.45, c=light)
    ax.axvline(0, lw=0.85, c="#535e68")
    ax.axhline(3.5, c="#bcc9d1", lw=0.6, xmin=-0.34, xmax=1, clip_on=False)
    for y, row in enumerate(B.iloc[::-1].itertuples()):
        r0 = row.R0_reduction_pct
        r1 = row.R1_reduction_pct
        ax.plot([r0, r1], [y, y], lw=0.86, c="#99a8b2", zorder=2)
        for value, other, mark, colour in [(r0, r1, "o", blue), (r1, r0, "D", orange)]:
            ax.plot(
                value,
                y,
                ls="",
                marker=mark,
                color=colour,
                ms=4.85 if mark == "o" else 4.3,
                mec="white",
                mew=0.4,
                clip_on=False,
                zorder=4,
            )
            right = value > other
            txt = f"{value:+.1f}".replace("-", "−")
            ax.annotate(
                txt,
                (value, y),
                xytext=(4.7 if right else -4.7, 0),
                textcoords="offset points",
                ha="left" if right else "right",
                va="center",
                fontsize=7.75,
                bbox=dict(pad=0.2, facecolor="white", edgecolor="none"),
            )
    fig.savefig(
        out / "Ablation.pdf",
        metadata={
            "Title": "Ablation study of separate and adaptive bias corrections",
            "CreationDate": None,
        },
    )
    fig.savefig(out / "Ablation.svg", metadata={"Date": None})
    plt.close(fig)
