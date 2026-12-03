# JIPM v0.1.1 · 论文 v52.1 复现代码

论文题目为 *When joint interpretation improves prediction from paired perturbation measurements*。按主图或 SI 章节查找实验，用[图与章节索引](paper/paper_index.tsv)。按表号查找证据，用[补充表 S1–S99 索引](paper/si_table_index.tsv)。核对论文 SourceData 的原始文件，用[47 个来源成员对照表](paper/source_crosswalk.tsv)。本次变更、数字核验和复现范围见[中文审计报告](AUDIT_zh.md)。

## 软件引用与安装

[GitHub 仓库](https://github.com/anonymous-rl-lab/JIPM)提供源码、版本历史和使用说明。论文 v52.1 对应 [GitHub 发布版 v0.1.1](https://github.com/anonymous-rl-lab/JIPM/releases/tag/v0.1.1)。引用该版本时请使用 [Zenodo 软件归档 DOI 10.5281/zenodo.24764515](https://doi.org/10.5281/zenodo.24764515)，也可下载 [BibTeX 引用条目](CITATION.bib)。

从 [PyPI](https://pypi.org/project/jipm/0.1.1/) 安装论文使用的软件包，请运行以下命令。

```bash
python -m pip install jipm==0.1.1
```

以下复现实验所需的输入文件和研究脚本随 GitHub 发布版提供。v17 是这套复现代码的内部编号，原审计使用论文 v52 作为基线。论文 v52.1 沿用了该审计核对的图件和数值源文件。复现命令中的 v15 指原始工作流程。

## 首次使用

解压后进入 JIPM 目录。在 Linux x86-64 上安装 Python 3.12 和 requirements.txt 指定的依赖，Hsp12 轨迹拟合还需 C++17 编译器。代码目录应可写。每条研究命令使用仓库外的独立空输出目录，依赖安装后可以离线运行。

```bash
python -m pip install -r requirements.txt
python reproduce.py verify
python reproduce.py prepare
python reproduce.py paper all --out ../jipm-paper
python reproduce.py alignment --out ../jipm-protocols
python reproduce.py records check --out ../jipm-records
```

第一条核验命令检查发行文件哈希。准备命令无损恢复 61 个原始测量与预测文件。论文命令核对源数据和数值、重绘 6 张主图与 7 张补图，并在输出目录写入 paper_receipt.json。alignment 从真实拟合设计和逐对记录核验 Fong、Hsp12 与 PARPi 的分析协议。records check 从历史明细重算参考测量覆盖率和 Costanzo 成对得失。需要重跑完整参考测量模拟时，使用下列命令。

```bash
python reproduce.py records simulate --out ../jipm-reference-simulation
```

## 定位具体结果

| 要核查的问题 | 根目录命令参数 | 输出或证据 |
| --- | --- | --- |
| 理论有限样本、模拟和酵母 | `base five` 或 `base e1` 至 `base e5` | 五项研究的独立结果与逐项核验记录 |
| 三项主要应用 | `base trio` 或 `base fong`、`base atr`、`base parpi` | Fong 的端点边际、ATR 的 20 次外层拟合、PARPi 的校准与预测 |
| SI S16 原生提名与 S17 校正提名 | `base parpi`，或 `parpi-supplement all` | 前者计算 S16 校准后提名，后者重新拟合 S17 排名校正并核对候选选择 |
| ATR 的 RNA、亲本留出与亲本对应关系 | `atr-identity replay`、`atr-parent-holdout replay`、`atr-correspondence score` | 逐项重评分。对相应模块使用 `refit` 可重估参数 |
| PARPi 的亲本对应关系 | `parpi-correspondence replay` 或 `reseal` | 重评分或从封存的各随机种子拟合状态重建预测 |
| 当前运行支持的全部选项 | `list` | 包括 SI S18 的复现命令及兼容简写 |

表中参数接在 `python reproduce.py` 之后。各科学命令末尾加 `--out ../新目录`，SI 使用的 `--work` 同样有效。复现精度、封存预测和外部适配器完整重训的条件见[英文使用说明](README.md)与[运行记录](audit/scientific_alignment_runs.json)。

基础研究完成后的单项证据位于输出目录的研究子目录。`base five` 和 `base all` 同时提供当前汇总回执 `verification.json` 和 S18 使用的兼容回执 `V12_REPLAY_REPORT.json`。
