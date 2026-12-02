"""Rebuild the v52 supplementary ATR coverage figure S6 from stored effect estimates."""
from pathlib import Path
from argparse import ArgumentParser
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


HOLDOUT = Path(__file__).resolve().parents[2] / "studies/atr_parent_holdout/results"
COLORS = ("#007e76", "#774a9f")
SYMBOLS = ("o", "s")
INK = "#18342f"
GRID = "#dce6e3"
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5,
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.edgecolor": "#83938f", "pdf.fonttype": 42, "ps.fonttype": 42,
})
PDF_META = {"Creator": "JIPM", "CreationDate": None, "ModDate": None}


def draw_panel(fig, bounds, title_y, title, groups, xlim, ticks, axis_label):
    """Each group contains one row for each replicate direction."""
    fig.text(.026, title_y, title, fontsize=11, fontweight="bold", va="top")
    ax = fig.add_axes(bounds)
    ax.set(xlim=xlim, xticks=ticks, yticks=[], ylim=(-.55, len(groups)-.45))
    ax.grid(axis="x", color=GRID, linewidth=.55)
    ax.axvline(0, color="#748983", lw=.85, ls=(0, (2, 2)))
    ax.set_xlabel(axis_label, labelpad=2, fontsize=8)
    ax.tick_params(axis="x", pad=2, length=2)
    for i, (label, pair) in enumerate(groups):
        base = len(groups)-1-i
        ax.text(-.045, base, label, ha="right", va="center", fontsize=8.1,
                transform=ax.get_yaxis_transform(), linespacing=1.18)
        if i:
            ax.axhline(base+.5, color=GRID, lw=.6)
        assert len(pair) == 2
        for direction, (value, lo, hi) in enumerate(pair):
            y = base + (.18 if direction == 0 else -.18)
            ax.hlines(y, lo, hi, color=COLORS[direction], linewidth=1.35)
            ax.vlines([lo, hi], y-.05, y+.05, color=COLORS[direction], linewidth=1)
            ax.plot(value, y, marker=SYMBOLS[direction], markersize=4.8,
                    markeredgewidth=.45, markeredgecolor="white", color=COLORS[direction])
            signed = lambda x: f"{x:.2f}".replace("-", "−")
            ax.text(1.04, y, f"{signed(value)}   [{signed(lo)}, {signed(hi)}]",
                    va="center", ha="left", transform=ax.get_yaxis_transform(),
                    fontsize=7.5, color=COLORS[direction])


def read_triplets(frame, columns, scale=1):
    order = frame.sort_values("input_rep")
    assert order.input_rep.tolist() == [1, 2]
    return (order[columns].to_numpy() * scale).tolist()


def legend(fig):
    keys = [Line2D([], [], ls="none", marker=marker, color=color, markersize=5,
                   label=label) for marker, color, label in zip(
                       SYMBOLS, COLORS, ("Replicate 1 → 2", "Replicate 2 → 1"))]
    fig.legend(handles=keys, loc="upper right", bbox_to_anchor=(.99, .99),
               ncol=2, frameon=False, fontsize=8, handletextpad=.15, columnspacing=.9)


def extended(effects, target):
    fig = plt.figure(figsize=(7.1, 7.15))
    legend(fig)
    spec = [
        ("Measured RNA, unseen", "unseen", "correspondence_gain_real"),
        ("Replacements, unseen", "unseen", "correspondence_gain_permutation_mean"),
        ("RNA contrast I, seen", "seen", "real_minus_permuted_correspondence_gain"),
        ("RNA contrast I, unseen", "unseen", "real_minus_permuted_correspondence_gain"),
        ("Coverage contrast C", "unseen_minus_seen", "real_minus_permuted_correspondence_gain"),
    ]
    panels = [
        ("a   Total error", "total", .936, .561, (-13.2,23.5), [-10, -5, 0, 5, 10, 15, 20]),
        ("b   Combination-residual error", "combination", .468, .092, (-3.2,10.1), [-2, 0, 2, 4, 6, 8, 10]),
    ]
    for title, component, ytitle, yplot, xlim, xticks in panels:
        groups = []
        for label, coverage, term in spec:
            rows = effects.query("component == @component and coverage == @coverage and contrast == @term")
            groups.append((label, read_triplets(rows, ["estimate", "node_q025", "node_q975"], 1000)))
        draw_panel(fig, [.32, yplot, .37, .320], ytitle, title, groups,
                   xlim, xticks, "Absolute MSE contrast (× 10⁻³)")
    fig.savefig(target, metadata=PDF_META)
    plt.close(fig)


def verify(mse, effects):
    """Check raw arm losses and contrasts separately in both coverage conditions."""
    assert len(effects) == 90 and len(mse) == 84
    for (d, component), group in mse.groupby(["input_rep", "component"]):
        upper = effects[(effects.input_rep == d) & (effects.component == component)]
        records = {}
        for coverage, arm in group.groupby("coverage"):
            arm = arm.set_index("map")
            a, b = "mse_independent", "mse_synchronous"
            stable = arm.loc["permutation_mean"]
            np.testing.assert_allclose(stable[[a,b]].astype(float),
                                       arm.loc[[f"perm{i:02d}" for i in range(1,6)], [a,b]].mean())
            s_real = arm.loc["real", a] - arm.loc["real", b]
            s_perm = stable[a] - stable[b]
            rows = upper[upper.coverage == coverage].set_index("contrast")
            estimates = {"correspondence_gain_real":s_real, "correspondence_gain_permutation_mean":s_perm,
                         "real_minus_permuted_correspondence_gain":s_real-s_perm,
                         "rna_gain_independent":stable[a]-arm.loc["real",a],
                         "rna_gain_synchronous":stable[b]-arm.loc["real",b]}
            for key, value in estimates.items():
                np.testing.assert_allclose(value,rows.loc[key,"estimate"],rtol=1e-9,atol=2e-15)
            records[coverage] = estimates
        delta = upper[upper.coverage == "unseen_minus_seen"].set_index("contrast")
        for key, unseen in records["unseen"].items():
            np.testing.assert_allclose(unseen-records["seen"][key],delta.loc[key,"estimate"],atol=2e-15)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    effects = pd.read_csv(HOLDOUT / "paired_effects.tsv", sep="\t")
    mse = pd.read_csv(HOLDOUT / "mapping_mse.tsv", sep="\t")
    verify(mse, effects)
    extended(effects, args.out / "ATR_parent_coverage.pdf")
