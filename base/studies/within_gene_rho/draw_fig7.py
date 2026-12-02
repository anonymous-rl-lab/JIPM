"""Redraw Fig. 7 from the partner-selection verification outputs."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent
INK, MUTED, LINE = "#24323D", "#61717D", "#DCE3E7"
BLUE, PURPLE = "#0072B2", "#9B5A92"


def read_rows(data, name):
    with (data / (name + ".csv")).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def assemble(data):
    direction = {"D1_Y2": "R1 → R2", "D2_Y1": "R2 → R1"}
    within = []
    for r in sorted(read_rows(data, "task_summary"), key=lambda r: (r["batch"], r["direction"])):
        within.append((r["batch"], direction[r["direction"]], int(r["anchors"]),
                       int(r["sr_hits"]), int(r["kpmf_hits"])))
    strict = read_rows(data, "crossbatch_both_replicates_required")
    across = []
    for r in sorted(read_rows(data, "crossbatch_summary"), key=lambda r: r["source_batch"]):
        src, tgt = r["source_batch"], r["target_batch"]
        group = [row for row in strict if (row["source_batch"], row["target_batch"]) == (src, tgt)]
        count = int(r["eligible_anchors"])
        if len(group) != count or len({row["anchor"] for row in group}) != count:
            raise ValueError(f"Inconsistent target-replicate ledger for {src} → {tgt}")
        for row in group:
            if any(row[k] not in {"True", "False"} for k in ("sr_hit", "kpmf_hit")):
                raise ValueError("Unrecognized target-replicate hit flag")
        direction_label = f"{src} → {tgt}"
        across.append((direction_label, "Mean ρ", count, int(r["sr_hit_count"]), int(r["kpmf_hit_count"])))
        across.append((direction_label, "Both replicates", count,
                       sum(v["sr_hit"] == "True" for v in group),
                       sum(v["kpmf_hit"] == "True" for v in group)))
    return within, across


def draw_panel(ax, letter, title, headers, rows, scale):
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.50, 5.68)
    ax.axis("off")
    def write(x, y, text, size=8, color=INK, bold=False, ha="left"):
        ax.text(x, y, text, ha=ha, va="center", fontsize=size, color=color,
                fontweight="bold" if bold else "normal")
    write(0.006, 5.34, letter, size=12, bold=True)
    write(0.043, 5.31, title, size=10, bold=True)
    columns = (0.012, 0.193, 0.464, 0.597)
    write(columns[0], 4.22, headers[0], size=7.6, color=MUTED)
    write(columns[1], 4.22, headers[1], size=7.6, color=MUTED)
    write(columns[2], 4.22, "PaD-SR", size=7.6, color=MUTED, ha="center")
    write(columns[3], 4.22, "K-PMF-b", size=7.6, color=MUTED, ha="center")
    write(0.824, 4.22, "Net hits (anchors)", size=7.6, color=MUTED, ha="center")
    ax.axhline(3.71, color=LINE, linewidth=0.75)
    ax.axhline(1.5, color=LINE, linewidth=0.55)
    zero = 0.747
    ax.plot([zero, zero], [-0.36, 3.53], color="#B8C7D0", lw=0.8)
    for i, (group, criterion, total, sr, kpmf) in enumerate(rows):
        y = 3 - i
        if i == 0 or group != rows[i - 1][0]:
            write(columns[0], y, group, size=8.1, bold=True)
        write(columns[1], y, criterion, size=8.1)
        write(columns[2], y, f"{sr}/{total}", ha="center")
        write(columns[3], y, f"{kpmf}/{total}", ha="center")
        delta = sr - kpmf
        end = zero + scale * delta
        color = BLUE if delta >= 0 else PURPLE
        ax.add_patch(Rectangle((min(zero, end), y - 0.16), abs(end - zero), .32,
                               facecolor=color, edgecolor="none"))
        write(end + (0.011 if delta >= 0 else -0.011), y,
              f"{delta:+d}".replace("-", "−"), bold=True,
              color=color, ha="left" if delta >= 0 else "right")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "output")
    parser.add_argument("--output", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    within, across = assemble(args.data)
    scale = .196 / max(abs(sr - base) for _, _, _, sr, base in within + across)
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                         "svg.fonttype": "none", "svg.hashsalt": "PaD-Fig7"})
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 3.42))
    fig.subplots_adjust(left=.008, right=.992, bottom=.015, top=.985, hspace=.15)
    draw_panel(axes[0], "a", "One nomination per anchor, tested in the other replicate",
               ("Batch", "Input → test"), within, scale)
    draw_panel(axes[1], "b", "Source-batch nominations tested in the other batch",
               ("Source → test", "Target criterion"), across, scale)
    args.output.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output / "Fig7.pdf", metadata={"CreationDate": None})
    fig.savefig(args.output / "Fig7.svg", metadata={"Date": None})
    fig.savefig(args.output / "Fig7.png", dpi=400)
    plt.close(fig)


if __name__ == "__main__":
    main()
