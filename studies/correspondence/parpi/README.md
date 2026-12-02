# PARPi 亲本对应关系的机制检验

本包保存 JIPM 的 ATR 机制检验通过预设门槛后，在 2022、2023 两个 PARPi 批次上的迁移实验。软硬件只需读取包内文件，即可从原精度的 RNA、逐关系功能测量和训练标签重新拟合模型；也可从冻结预测直接复算所有结果。

**问题。** 对两个在训练中出现过的亲本，保留 RNA 和功能测量的同一亲本对应，能否提高预留双扰动药物表型的预测精度？依据预测时可得的输入，哪些组合对这种对应更敏感？2022 年有 6,486 个测试组合，2023 年有 6,258 个，每个组合有两个输入重复／相对重复目标方向。

**怎样读。** `parpi_ready/TRANSFER_PROTOCOL.md` 是在揭晓 ATR 本轮结果前确定的设计。`evidence/atr_gate/gate.json` 记录了启动迁移的 ATR 判定。`observed/results/summary.csv` 保存两批次、两个方向的总体、分组和不确定性结果；同目录的 `pair_ledger.csv.gz` 保存全部 25,488 条实测配对记录，`top_changes.csv` 包含每个方向改善或变差最大的组合。原始增益是独立对称模型的平方误差减去同步对齐模型的平方误差，正值代表保留对应带来改善。范围是基于共同基因节点的 2,000 次配对重加权分布的中央 95%。固定比较针对两个输入的结合方式，使用纯核模型；旧版应用包含另行估计的共享和低秩项。

## 运行

要求 Python 3.11 或更新版本，推荐用实跑的 Python 环境版本（见 `provenance/runtime.json`）和 `requirements.txt` 中的依赖。从代码仓库切换到 `studies/correspondence/parpi`。命令自动从包内无损列存储恢复原数据并核对 SHA-256。

```bash
python -m pip install -r requirements.txt
python reproduce.py verify
python reproduce.py preflight
python reproduce.py replay --work replay_output
python reproduce.py audit --work independent_output
python reproduce.py reseal --work reseal_output
python reproduce.py refit --work full_refit --workers 1
```

| 命令 | 它验证的步骤 |
|---|---|
| verify | 对包内清单逐文件核对 SHA-256。 |
| preflight | 重建 v12 原生文件布局，逐批核查基因、转录本坐标、组合划分、输入哈希和 guide 匹配。 |
| replay | 读取封存的双方法预测，核对封存哈希，再打开独立保存的目标文件。逐项复算并核对误差、分组对比、关系账本、极值及重加权范围。 |
| audit | 独立评分程序从十二组种子文件重建分组和预测，再核对所有配对损失、分位数与计数。固定输出可见 `observed/results/independent_audit.json`。 |
| reseal | 从实跑留存的 12 组种子输出重建预测，训练侧学习中位数切点，合并三种子，并检查逐字节再现原始封存表。 |
| refit | 从原精度预测输入和训练侧标签，重新估计 PCA、变换、核及岭回归参数，分别运行两批次、两方向、三个训练地标集。两臂同折使用相同设置，全部预测封存后再读取目标并评分。 |

`--workers 1` 逐任务运行以节省内存；可按机器资源提高。不同工作目录分别保存输出，命令省略 `--work` 时使用临时目录。封存的时间戳标识运行时间。软件版本、数值后端和硬件可能导致重拟合末位差异，验收使用数值容差，并逐条核对所有组合身份和分组。直接重算封存预测的评分输出则逐文件比较。原实验没有使用本轮 PARPi 测试读数选参。

## 数据与代码

- `data/shared` 保存两个批次逐字节相同的 503 × 8,248 RNA 文件与质量表。两个批次使用同一转录本坐标，标准化在各自训练数据中完成。
- `data/original` 保存全体行的原始合格特征、划分，以及独立文件内仅对应 train 和 development 的训练标签；`data/matched` 保留四份 v12 的原精度 guide 匹配功能输入；`data/targets` 单独保存评分阶段使用的目标。评分限于预设的 primary_pair_test 关系。
- `provenance` 给出原研究 GSE284018 药物筛选计数、RNA 和 HGNC 源地址与校验记录。本包从研究使用的已处理输入完整重拟合；原始读数到已处理表的流程属于 v12 的数据准备阶段。
- `base/engine/studies/parpi_optimization_v2/code` 保存拟合依赖。两个研究共用 `studies/correspondence/atr/engine` 中的核计算；`parpi_ready` 保存输入预检、每种子的拟合、封存与评分代码。
- `observed/seeds` 保存十二组实测拟合产生的两臂预测、地标身份、逐行输入分差、中位数计算所需信息及数值核验；`observed/seal` 保存附哈希的封存预测；`observed/results` 保存评分结果。

## 本次实跑结果

| 批次 | 输入→目标重复 | 保留亲本对应的 MSE 相对改善 | 高组与低组的平方误差改善差 |
|---|---|---:|---:|
| 2022 | D1→Y2 | +0.972% | −5.925 × 10⁻⁸ |
| 2022 | D2→Y1 | +2.278% | +0.000027 |
| 2023 | D1→Y2 | +1.947% | +0.000070 |
| 2023 | D2→Y1 | +2.727% | -0.000029 |

保留对应后，两批次的四个重复方向均有整体 MSE 改善，其中两个方向的重加权范围全高于零。高、低组的收益差为两正两负，四项重加权范围均跨零，未达到预设的全四项一致条件。完整 95% 重加权范围、样本数和逐关系变化见结果表。同步核的一个 2022 年种子另经原 v12 稠密算法从训练数据复算，全部 6,486 个留出组合的最大预测差为 8.25×10⁻¹² 以内。
