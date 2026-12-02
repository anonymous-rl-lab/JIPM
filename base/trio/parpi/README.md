# PARPi 组合表型预测与固定预算搭档选择

从 v17 仓库根目录运行 `python reproduce.py base parpi --out ../parpi-results`。

统一入口会从本包恢复计算所需的输入，并调用本目录中的训练和评分程序。输出目录须为空且位于原始目录之外。使用总包登记的 Python 数值环境，约需 1.1 GB 临时磁盘。所有计算离线，临时还原文件在运行结束后清理。

## 计算流程

1. 核对归档文件签名，还原原分折、整对留出的训练预测、三种子预测、表型及目标读出。
2. 在每一批次和重复方向上，利用原训练池的五次整对留出拟合一个标量 γ。同一关系在五次留出中出现多次时，先在该关系内平均，再给每个关系相同权重。两个亲本均已见时，以 γ 调整原完整估计器与去低秩估计器间的差值。出现一个或两个未见亲本时使用该训练侧的去低秩估计器。原预测器取原来训练产生的三种子预测，新拟合参数共四个。
3. 在读取目标测量计分前，写出 122,442 条关系－方向预测并记录签名。重新计算原有 11 个模型的 198 项 MSE、每对关系的平方误差和原基因节点重加权区间。
4. 将同一批封存预测和来源重复的无药双株测量用于每个锚点的一位搭档选择。在原池中按预测用药变化排序，以另一重复的敏感化读出判定得失。封存提名后打开目标标签，生成完整锚点账本、改选名单、真命中和损失、共同候选池三方比较与跨批双重复结果。另重算 v42 的 20 个原始研究输出与图 7 的 3 种文件。

## 可查结果

上述命令将 PARPi 研究结果写入 `../parpi-results/parpi/`。例如，S16 逐锚点账本的完整相对路径为 `../parpi-results/parpi/partners/scored_ledger.csv.gz`。上一级的 `../parpi-results/verification.json` 用于索引本次运行的研究。

| 对象 | 相对于 `../parpi-results/parpi/` 的路径 |
|---|---|
| 四个新拟合系数与开发外折重叠检查 | parpi/coefficients.csv |
| 两个批次、两方向及其平均 MSE | parpi/metrics.csv |
| 全部封存预测与逐对实测损失 | parpi/predictions.csv.gz、parpi/pairs_evaluated.csv.gz |
| 原稿 198 个模型 MSE | parpi/v42_all_11_original_models.csv |
| 原提名核验和 10,000 次锚点重加权 | partners/v42_partner_verification.json、partners/anchor_reweighting.json |
| 每个锚点候选、实测排名、改选及得失 | partners/scored_ledger.csv.gz、partners/changed_nominations.csv、partners/new_and_lost_hits.csv |
| 数值检查结果 | verification.json |

已见组合上，原完整模型比 K-PMF-b 的两个批次平均 MSE 降幅为 7.44% 和 8.64%。含一个未见亲本的组合按预定规则回退后，比原完整模型的平均 MSE 分别降低 1.56% 和 1.92%；含两个未见亲本时分别降低 2.09% 和 3.08%。固定预算下，1,174 个名额命中 1,113 次；相对 K-PMF-b 修 22、损 4。对原 PaD，HUS1 换为 FANCD2 后新增一条命中，RAD9A 换为 SMG9 后损失一条。

压缩包保存源程序与基准输出指纹。重新生成时，哈希覆盖每个表的全部行。带 gzip 封装的表对解压后的字节计算哈希，以免 gzip 时间戳影响检验。数值依赖与线程设置按原环境使用。

已见基因采取 γ=1 的既有强度时，`legacy_prediction` 给出原完整估计器在这些行上的原值，`matched_no_L` 给出未见基因回退所需的已拟合对照。逐对结果中的字段名为 `no_L_prediction`。如需得到“已见保留 γ=1、未见回退”整列预测，在 `primary_pair_test` 行取 `legacy_prediction`，其他行取 `no_L_prediction`。已见池的原提名直接对应 γ=1，相对 K-PMF-b 修 21、损 3。训练侧拟合四个 γ 后，已见池的主分析提名相对 K-PMF-b 修 22、损 4，净增同为 18，两次改选仅来自这四个拟合 γ。两个版本分别在 `scored_ledger.csv.gz` 的 `legacy` 与 `unified` 行。报告中 2023/2022 批四任务 γ 依次为 0.91753/0.95635、0.85574/0.90883，两个批次已见组合的双向合并 MSE 相对 γ=1 分别降低 0.00495% 和升高 0.01526%。
