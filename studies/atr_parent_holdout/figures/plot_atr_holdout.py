"""Plot four matched ATR arms and their prespecified paired contrasts."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


COLORS = {"seen": "#166963", "unseen": "#9a452b"}
HEADERS = {"seen": "Both parents seen", "unseen": "Both parents withheld"}
MARKERS = {"seen": "o", "unseen": "s"}
COVERS = tuple(COLORS)
ARMS = [("real", "mse_synchronous"), ("permutation_mean", "mse_synchronous"),
        ("real", "mse_independent"), ("permutation_mean", "mse_independent")]
LABELS = ["Synchronized  ·  authentic RNA", "Synchronized  ·  reassigned RNA",
          "Separate  ·  authentic RNA", "Separate  ·  reassigned RNA"]
OUTCOMES = {"total": "Total", "combination": "Residual"}
SLATE = "#203145"
MUTED = "#516171"


def four_cell_panel(ax, data, direction, left):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    coords = [.53, .66, .82, .95]
    ax.text(0, 1.0, f"{'a' if left else 'b'}   Repeat {direction} → {3-direction}",
            va="top", weight="bold", fontsize=14, color=SLATE)
    ax.text(0, .69, "Model and RNA archive", fontsize=9, weight="bold", color=MUTED)
    for j, coverage in enumerate(COVERS):
        xx = coords[2*j:2*j+2]
        ax.text(np.mean(xx), .82, HEADERS[coverage], fontsize=9.2,
                ha="center", color=COLORS[coverage], weight="bold")
        ax.plot([xx[0]-.05, xx[1]+.05], [.79, .79], lw=1.35, color=COLORS[coverage])
        for x, comp in zip(xx, OUTCOMES):
            ax.text(x, .69, OUTCOMES[comp], fontsize=9, ha="center", color=MUTED)
    for i, ((mapping, metric), label) in enumerate(zip(ARMS, LABELS)):
        y = .55 - .14*i
        if i in (0, 2):
            ax.axhspan(y-.052, y+.073, color="#f1f5f5", zorder=0)
        ax.text(0, y, label, fontsize=9, va="center", color=SLATE)
        for x, (coverage, comp) in zip(coords, [(c,k) for c in COVERS for k in OUTCOMES]):
            value = data.at[(direction,coverage,mapping,comp), metric]
            ax.text(x, y, f"{value:.5f}", ha="center", va="center", fontsize=9,
                    color=SLATE, fontfamily="DejaVu Sans Mono")


def paired_effect_panel(ax, data, contrast, title):
    ax.set_title(title, loc="left", fontsize=12, weight="bold", color=SLATE, pad=14)
    ax.axvline(0, color="#293b47", lw=1)
    ax.grid(axis="x", color="#e2e8eb", lw=.65)
    ax.set_axisbelow(True)
    labels = []
    lows, highs = [], []
    for row, (component, rep) in enumerate([(k,r) for k in OUTCOMES for r in (1,2)]):
        labels.append(f"{OUTCOMES[component]}   {rep} → {3-rep}")
        if row == 2:
            ax.axhline(1.5, color="#c9d3d7", lw=.85)
        for cover, offset in (("seen", -.14), ("unseen", .14)):
            r = data.loc[(cover,rep,component,contrast)]
            est, lo, hi = (1000*r[k] for k in ("estimate","node_q025","node_q975"))
            ax.plot([lo, hi], [row+offset]*2, c=COLORS[cover], lw=1.7)
            ax.scatter([est], [row+offset], c=COLORS[cover], s=29,
                       marker=MARKERS[cover], zorder=3)
            lows.append(min(lo,est))
            highs.append(max(hi,est))
    ax.set_ylim(3.5,-.5)
    low = min(0, min(lows)); high = max(0, max(highs)); pad = (high-low)*.08
    ax.set_xlim(low-pad, high+pad)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.set_yticks(range(4), labels)
    ax.tick_params(axis="y", length=0, pad=8, labelsize=10)
    ax.set_xlabel("Reduction in MSE (×10⁻³)", labelpad=8, fontsize=10)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.spines["bottom"].set_color("#b6c1c8")


def make_figure(results, destination, preview):
    errors = pd.read_csv(results/"mapping_mse.tsv",sep="\t").set_index(
        ["input_rep","coverage","map","component"],verify_integrity=True)
    effects = pd.read_csv(results/"paired_effects.tsv",sep="\t").set_index(
        ["coverage","input_rep","component","contrast"],verify_integrity=True).sort_index()
    for rep in (1,2):
        for cover in COVERS:
            for component in OUTCOMES:
                scores = errors.loc[(rep, cover, "real", component)]
                null = errors.loc[(rep, cover, "permutation_mean", component)]
                compare = effects.loc[(cover, rep, component)]
                assert np.isclose(null["mse_synchronous"]-scores["mse_synchronous"],
                                  compare.loc["rna_gain_synchronous","estimate"], atol=1e-10)
                assert np.isclose(scores["mse_independent"]-scores["mse_synchronous"],
                                  compare.loc["correspondence_gain_real","estimate"], atol=1e-10)
    plt.rcParams.update({"font.family":"DejaVu Sans", "pdf.fonttype":42,
                         "axes.labelcolor":SLATE,"xtick.color":MUTED,"ytick.color":MUTED})
    fig = plt.figure(figsize=(13,7.65), facecolor="white")
    fig.text(.053,.957,"RNA profiles and parent correspondence under parent holdout",
             fontsize=19,weight="bold",color=SLATE)
    split_summary = pd.read_csv(results.parent/"splits"/"split_summary.tsv", sep="\t")
    warm = split_summary[split_summary["split"].str.endswith("_seen")]
    cold = split_summary[split_summary["split"].str.endswith("_unseen")]
    assert sorted(warm.outer_test) == sorted(cold.outer_test)
    subtitle = (f"ATR inhibitor screen   |   {warm.outer_test.sum():,} fixed evaluation pairs   |   "
                f"{warm.query_parent_count.sum()} parents across {len(warm)} disjoint evaluation blocks")
    fig.text(.053,.921,subtitle,
             fontsize=11,color=MUTED)
    fig.text(.053,.868,"Held-out mean squared error",fontsize=12,weight="bold",color=SLATE)
    for idx in range(2):
        ax=fig.add_axes([.053+idx*.47,.56,.453,.275])
        four_cell_panel(ax,errors,idx+1,idx==0)
    fig.legend(handles=[Line2D([0],[0],marker=MARKERS[k],markersize=6,
                               color=COLORS[k],lw=1.5,label=HEADERS[k]) for k in COVERS],
               loc="center",bbox_to_anchor=(.5,.526),ncol=2,frameon=False,fontsize=10)
    a=fig.add_axes([.126,.179,.357,.27])
    paired_effect_panel(a,effects,"rna_gain_synchronous","c   Authentic RNA gain, synchronized model")
    b=fig.add_axes([.616,.179,.357,.27])
    paired_effect_panel(b,effects,"correspondence_gain_real","d   Correspondence gain, authentic RNA")
    fig.text(.053,.085,"Residual MSE is calculated after projecting errors off additive parent effects within each evaluation block. Reassigned RNA is the mean loss of five fixed maps.",
             fontsize=9.2,color=MUTED)
    fig.text(.053,.054,"In c and d, positive values indicate lower loss with authentic RNA and synchronized exchange, respectively. Lines span the central 95% of 2,000 paired gene reweightings.",
             fontsize=9.2,color=MUTED)
    destination.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(destination)
    if preview:
        fig.savefig(preview,dpi=125)
    plt.close(fig)


if __name__ == "__main__":
    root=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=root/"results")
    parser.add_argument("--pdf",type=Path,default=root/"figures"/"JIPM_ATR_Parent_Holdout.pdf")
    parser.add_argument("--preview",type=Path)
    args=parser.parse_args()
    make_figure(args.results,args.pdf,args.preview)
