"""Render Fig. 3 from the paired-accuracy table. Requires matplotlib, numpy and pandas."""

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

native = ["CoRD", "typed-PGD", "Typed GIN-MMD", "Spectral-MMD", "Orbit-MMD", "GIN-FD"]
levels = [10, 30, 50, 70, 100]
mpl.rcParams.update(
    {
        "font.family": "Liberation Sans",
        "font.size": 11,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "mathtext.fontset": "stix",
        "lines.solid_capstyle": "round",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
    }
)
ink = "#142837"
muted = "#3F5667"
grid = "#D6DFE5"
cs = ["#007669", "#C6511A", "#923B74", "#668136", "#3865AA", "#72549B"]
markers = "o^DsPv"
styles = [
    "-",
    (0, (5, 2.6)),
    (0, (2, 1.75)),
    (0, (6, 1.9, 1.2, 1.9)),
    (0, (1.2, 2)),
    (0, (7, 2.5)),
]


def controlled(scope, paired):
    raw = paired[(paired.scope == scope) & (paired.bank == "All")]
    z = raw[raw.task == "vs_zero"].pivot(
        index="method", columns="high", values="half_tie"
    )
    rates = raw[raw.task == "within"].set_index("method")


    fig = plt.figure(figsize=(11.7, 4.12), facecolor="white")
    a, b = [
        fig.add_axes(rect)
        for rect in ([0.077, 0.19, 0.323, 0.659], [0.44, 0.087, 0.555, 0.762])
    ]
    for x, h in [
        (0.004, "(a)  Single-layer permutations"),
        (0.44, "(b)  Weak vs. strong within-group shifts"),
    ]:
        fig.text(
            x, 0.94, h, ha="left", va="center", fontsize=17.2, weight="bold", color=ink
        )

    def sty(j):
        return dict(
            color=cs[j],
            lw=2.35 if j == 0 else 1.75,
            ls=styles[j],
            marker=markers[j],
            ms=[6.35, 6.75, 6.3, 6.1, 7.1, 6.7][j],
            mec="white" if j in (0, 1, 4) else cs[j],
            mew=0.78 if j in (0, 1, 4) else 1.26,
            mfc=cs[j] if j in (0, 1, 4) else "white",
            zorder=10 - j,
            clip_on=False,
        )

    bottom = 70 if z.loc[native].min().min() >= 70 else 60
    a.set_ylim(bottom - 1.0, 101.5)
    a.set_yticks(range(bottom, 101, 5 if bottom == 70 else 10))
    a.set_xlim(7.0, 103.5)
    a.set_xticks(levels)
    a.grid(axis="y", color=grid, lw=0.72)
    a.set_axisbelow(True)
    a.tick_params(labelsize=15.3, labelcolor=muted, pad=3.5)
    for j, m in enumerate(native):
        a.plot(levels, z.loc[m, levels], **sty(j))
    a.set_xlabel("Target permutation rate (%)", fontsize=15.5, color=ink, labelpad=7)
    a.set_ylabel("Paired accuracy (%)", fontsize=15.5, color=ink, labelpad=6.5)
    b.axis("off")
    b.set_xlim(0, 100)
    b.set_ylim(0, 7)

    def cell(x, y, s, sz=15.4, col=ink, bold=False, ha="right"):
        b.text(
            x,
            y,
            s,
            fontsize=sz,
            color=col,
            ha=ha,
            va="center",
            weight="bold" if bold else "normal",
        )

    for x, s in zip(
        [0.9, 49, 60, 80.0, 99.5],
        ["Evaluator", "Correct", "Tied", "Reversed", "Accuracy"],
    ):
        cell(x, 6.55, s, 14.6, muted, True, "left" if x == 0.9 else "right")
    b.hlines([6.05, 0.03], 0, 100, color=ink, lw=0.95)
    b.axhspan(5.05, 6.05, color="#EAF6F3", lw=0, zorder=-1)
    for j, m in enumerate(native):
        row = rates.loc[m]
        y = 5.55 - j * 1.004
        b.plot([0.7, 4.4, 8.1], [y] * 3, markevery=[1], **sty(j))
        cell(9.6, y, m, 15.3, cs[0] if j == 0 else ink, j == 0, "left")
        for x, nm in zip([49, 60, 80.0], ["higher", "tied", "lower"]):
            cell(x, y, str(int(row[nm])))
        cell(99.5, y, f"{row.half_tie:.2f}%", 15.4, cs[0] if j == 0 else ink, j == 0)
        if j < 5:
            b.hlines(y - 0.502, 0, 100, color=grid, lw=0.66)
    return fig


def render(paired, root):
    fig = controlled("all", paired)
    fig.savefig(
        root / "Sensitivity.pdf", metadata={"CreationDate": None, "ModDate": None}
    )
    fig.savefig(root / "Sensitivity.svg", metadata={"Date": None})
    fig.savefig(root / "Sensitivity.png", dpi=130)
    plt.close(fig)
