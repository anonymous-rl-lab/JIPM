# ATR v3 数据来源、定义与溯源

本文件依据工作中已经保存的 GEO、Figshare、论文 XML、下载清单及实际文件校验结果整理。它没有把重新分析说成新增生物学测量。

## 1. 功能读数 D 与预测目标 Y

**研究：** Herken et al., *Large-scale mapping of environmental-genetic interactions illustrates the dynamic nature of cell-cycle and DNA repair regulation*, Molecular Cell (2026)。

- 论文 DOI：[10.1016/j.molcel.2026.01.025](https://doi.org/10.1016/j.molcel.2026.01.025)
- 论文全文：[PMC13068139](https://pmc.ncbi.nlm.nih.gov/articles/PMC13068139/)
- 数据登记：[GSE312636](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE312636)
- 本次使用的 GI experiment 1 文件：[GSE312636_GI_expt1_counts.txt.gz](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE312nnn/GSE312636/suppl/GSE312636_GI_expt1_counts.txt.gz)
- 作者分析代码：[bherken/herken2024_originalcode](https://github.com/bherken/herken2024_originalcode)

包内副本：`data/raw/Herken_GI1_counts.txt.gz`，8,996,156 bytes。

SHA-256：`105353899a4b91bc5446bfacc20ee91a13ff6bf17f8d53805fc8bb543f2a1403`。

源文件列为 `double, Rep1_T0, Rep1_UT, Rep1_DRUG, Rep2_T0, Rep2_UT, Rep2_DRUG`。两个重复均在同一实验体系中获得；这里不把两个方向当成两项独立研究。

### Y 的精确定义

对合格构建 c、重复 r、端点 e：

\[
z_{c,r,e}=\log_2\frac{n_{c,r,e}+10}{n_{c,r,T0}+10}
-\operatorname{median}_{u\in\mathrm{qualified\ NTC/NTC}}
\left[\log_2\frac{n_{u,r,e}+10}{n_{u,r,T0}+10}\right].
\]

目标 `Y_r(A,B)` 是同一无序基因对所有合格双扰构建的 `z_(c,r,DRUG)` 算术平均。构建须在两个重复均满足 T0≥50，并满足源协议中最低 guide 与排列覆盖。未按 endpoint 强弱筛选，endpoint 为零也保留。

**该读数表示相对 NTC 的对数丰度耗竭/富集。没有按群体倍增数归一化，不能等同于绝对生长率、活细胞比例或直接机制参数。**

单扰先在每个目标 guide 内平均合格构建，再对两个目标 guide 等权平均。D 包含另一重复的未药 A、未药 B、药下 A、药下 B、未药 AB 五个数；药下 AB 的目标从 D 中排除。训练时允许使用目标重复中其他训练组合的 Y。

### 共享测量及相关性

不同组合复用同一基因、guide、单扰测量与 NTC 中心化控制，因此误差不应被视为逐 pair 独立。同一重复内 UT_AB 与 DRUG_AB 也共享该构建的 T0。D1→Y2 的安排分离了同一对 AB 的输入/目标重复，但组合间及正反方向之间仍有关联。

这不是自动的信息泄漏。主任务本来就是已知基因之间的新组合补全，相关的单扰信息属于可用输入。评价需要完整无序基因对分组、配对比较及考虑端点基因共享的重采样。正反方向与 CV 折不能作为新增独立实验的数量。

## 2. 单基因 RNA 输入 E

**研究：** Replogle et al., *Mapping information-rich genotype-phenotype landscapes with genome-scale Perturb-seq*, Cell (2022)。

- 论文 DOI：[10.1016/j.cell.2022.05.013](https://doi.org/10.1016/j.cell.2022.05.013)
- 论文全文：[PMC9380471](https://pmc.ncbi.nlm.nih.gov/articles/PMC9380471/)
- 处理后数据登记：[Figshare article 20029387](https://api.figshare.com/v2/articles/20029387)
- 使用文件：[K562_gwps_normalized_bulk_01.h5ad，file 35773217](https://ndownloader.figshare.com/files/35773217)
- 原始测序登记：[PRJNA831566](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA831566)

原 H5AD 为 374,587,922 bytes。官方 MD5：`a3dfaa94ea8724217f5ecb1e14a5f0c8`；本次实际 SHA-256：`37e48c474d8b5dead4151f96ea8f5fe7bbe6beb10eeea48685b740c3f74490a2`。

源矩阵为 11,258×8,248，按作者提供的控制参考 z 标准化伪 bulk 尺度保存。抽取 311 个目标构建，使用 filtered-cell count 在同基因内加权，得到 295×8,248 矩阵；514 个核心 NTC 构建用于控制均值。所有 8,248 个表达列都保留，源非有限值转成 NaN 并保留缺失掩码，抽取阶段不进行插补。自响应与相互 RNA 响应没有从全转录组表示中遮蔽。

建模所需的 prepared `data/gene_expression.npz` 与 `data/gene_quality.csv` 已在包内。**复跑模型与评分不需要下载 374 MB H5AD。** 只有从源重新抽取 RNA 时才需要用 `--rna-h5ad` 指定该文件。

## 3. 基因注释与历史分组辅助文件

`data/source_metadata/` 保存抽取所需的小型辅助文件：原 224 基因分组、24,976 对初始分组、原协议、295 基因 Herken/Replogle 映射及 RNA 行注释。原分组只用于重建原数据宇宙；v3 的外层评价划分位于 `protocol/splits/`。

HGNC 完整快照来源：[hgnc_complete_set.txt](https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt)，历史取得时间 2026-11-27 23:37:03 UTC；当时记录 Last-Modified 为 2026-11-23 17:19:30 GMT。完整源文件 17,037,207 bytes，SHA-256：`46b83736ec351f15e22331575dce2f08416c5233765b26a08c65e6b42e56b651`。

包内保留精确的 295 行 `hgnc_id`、`ensembl_gene_id` 子集，这是 RNA 抽取脚本实际读取的全部 HGNC 信息；不依赖今后更新的在线 HGNC 文件。子集衍生规则、源 hash、各辅助文件及 prepared 输入 hash 见 `data/source_metadata/source_manifest.json`。

## 4. 数据复现与模型复现的关系

`code/rebuild_source_inputs.py` 支持检查 prepared 文件、从功能原始计数重建、从官方 H5AD 重建 RNA，或两者同时重建。它仅向指定的独立输出目录写入结果，不覆盖 `data/` 中供模型使用的 prepared 输入。

本次已从原始功能计数和 RNA H5AD 重建并逐项核对。功能主要表逐字节相同；RNA 所有数组和缺失位置完全相同；两个重复的全部 24,750 个目标与历史目标表最大差均为 1.776×10⁻¹⁵。相关审计见 `audit/data_reconstruction/`。新的可搬运入口也有单独验证结果。

这些结果证明数据构建可复现。模型重做、留出预测和稳定性判断由 `code/run_all.py`、`code/score_results.py` 及相应结果报告负责。
