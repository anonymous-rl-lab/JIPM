"""Format the predeclared primary and component contrasts from the saved score tables."""
from pathlib import Path
import pandas as pd

base = Path(__file__).resolve().parent.parent
results = base / "results"
cells = pd.read_csv(results / "mapping_mse.tsv", sep="\t").set_index(["coverage", "input_rep", "component", "map"])
contrasts = pd.read_csv(results / "paired_effects.tsv", sep="\t").set_index(["coverage", "input_rep", "component", "contrast"])
parts = [("total", "总 MSE"), ("combination", "组合残差 MSE")]
cohorts = [("seen", "已见"), ("unseen", "未见")]
lines = []
for key,readout in parts:
    lines.extend(["## "+readout, "", "| 两亲本训练覆盖 | 重复方向 | 真实 RNA 分别 | 真实 RNA 同步 | 置换 RNA 分别 | 置换 RNA 同步 |",
                  "|---|---|---:|---:|---:|---:|"])
    for coverage, name in cohorts:
        for d in (1,2):
            cells_row = [cells.loc[(coverage,d,key,m),arm] for m in ("real","permutation_mean") for arm in ("mse_independent","mse_synchronous")]
            lines.append(f"| {name} | {d}→{3-d} | "+" | ".join(f"{x:.6f}" for x in cells_row)+" |")
    lines += ["", "| 覆盖 | 比较 | 1→2 收益 [中央 95% 范围] | 2→1 收益 [中央 95% 范围] |","|---|---|---:|---:|"]
    for coverage, name in cohorts + [("unseen_minus_seen", "未见减已见")]:
        for metric, label in [("rna_gain_synchronous","真实 RNA 收益，同步"),("rna_gain_independent","真实 RNA 收益，分别"),("correspondence_gain_real","亲本对应收益，真实 RNA"),("correspondence_gain_permutation_mean","亲本对应收益，置换 RNA"),("real_minus_permuted_correspondence_gain","对应收益的差中差")]:
            cols = []
            for d in [1,2]:
                r = contrasts.loc[coverage,d,key,metric]
                pct = r.get("relative_reduction_pct")
                eff = f"{r.estimate:+.6f} [{r.node_q025:+.6f}, {r.node_q975:+.6f}]"
                if pd.notna(pct):
                    eff += f"（{pct:+.2f}%）"
                cols.append(eff)
            lines.append("| "+" | ".join([name, label, *cols])+" |")
    lines.append("")
(results / "tables_cn.md").write_text("\n".join(lines)+"\n")
