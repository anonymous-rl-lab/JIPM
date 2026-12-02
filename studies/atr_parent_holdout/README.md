# ATR 亲本覆盖实验

三个留出基因块覆盖 178 个亲本。每个目标组合都在两个亲本已见和两个亲本未见的训练条件下各预测一次，共 5,191 个固定目标。四组比较交叉改变 RNA 档案归属（真实或五套固定置换）和两亲本交换方式（同步或各来源分别对称化）。两个重复方向分别计分。亲本未见指查询基因没有参与该折的拟合和选参；预测时可用的 RNA、单株功能测量及未处理双株测量仍可读取。

## 从总包根目录运行

用 Python 3.12 和本模块 `requirements.txt` 中的版本。以下命令离线读取总包内的输入。每次用新的工作目录。

```bash
python reproduce.py prepare
python studies/atr_parent_holdout/reproduce.py verify
python studies/atr_parent_holdout/reproduce.py replay --work /tmp/jipm-holdout-replay
python studies/atr_parent_holdout/reproduce.py splits --work /tmp/jipm-holdout-splits
python studies/atr_parent_holdout/reproduce.py refit --work /tmp/jipm-holdout-refit --workers 1 --threads 2
python studies/atr_parent_holdout/reproduce.py figure --work /tmp/jipm-holdout-fig
```

| 模式 | 输入、工作及可查产物 |
|---|---|
| verify | 校验模块文件的 SHA-256。 |
| replay | 从 `sealed/fits_and_targets.npz` 的 249,168 个全精度预测和实测目标重新计分。输出三个 TSV 和 `results/paired_ledger.tsv.gz`。对照 `results/replay_checksums.json` 逐字节核验，包括全部 20,764 行逐组合损益。 |
| splits | 从共享的 `base/trio/atr/` 与 `base/engine/studies/atr_v3/` 恢复原始 ATR 输入。重建冻结的监督前划分和训练侧标签，检查已见与未见任务的基因/供体隔离、训练量和测量质量。 |
| refit | 在上述输入上完成 72 个双臂拟合、5,184 个内层候选评估。将重拟后的三个计分表和重建的逐对账本与封存参照逐字段比较，浮点容差 `rtol=1e-7, atol=1e-8`。 |
| figure | 从随包的数值源表重绘单页 PDF。 |

已准备过相同输入时，`splits` 和 `refit` 接受 `--source PATH`。也可传 `--release-root PATH` 显式选择含 `base/` 的发行版根目录。统一入口的简写为 `python reproduce.py atr-coverage replay --out /tmp/jipm-coverage`。

## 实验记录

- `PROTOCOL_CN.md`、`splits/` 保存冻结设计、质量平衡结果、亲本角色和分折哈希。`splits` 命令重建各折行号并逐文件核验。
- `engine/` 和 `fits/` 保存模型代码、固定映射、各任务的搜索网格、选定参数和拟合记录。
- `results/REPORT_CN.md` 汇总科学结果，`mapping_mse.tsv` 保留全部五套置换，`block_mse.tsv` 保留逐块结果，`paired_effects.tsv` 保留覆盖差及 2,000 次基因重加权范围。组合残差只用于封存后计分。
- `audit/` 包含独立 QR 误差核验以及真实/置换档案的预测抽查。原独立复现包 SHA-256 和精简记录见 `compact_source.json`。

## English quick start

Run the five commands above from the combined release root. The two coverage conditions use identical query pairs in each evaluation block. A fixed whole-profile map gives each gene the same surrogate RNA record across partners. The shared measured inputs are available under base/ in this release. Replay reconstructs three score tables and the complete pair ledger from frozen predictions and targets, then checks their published SHA-256 digests. Refit runs the original 72 two-arm fitting jobs and checks the regenerated scores and ledger within the stated numerical tolerances.
