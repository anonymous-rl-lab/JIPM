# 从官方原始数据完整重训

`code/prepare_refit.py` 重建输入，`code/refit_all.py` 完成训练、预测封存和最终评分。每次完整重训都使用一个新的工作目录。原发布实验的模型、completion 文件、预测封存记录和测试标签不会被安装为新结果。

这是对已发布工件的**复现运行**。原数据、划分和实验结论已经存在，因此新运行不构成新的独立盲测；代码仍严格保留“训练和开发 → 冻结预测 → 提取测试标签 → 评分”的执行顺序。

## 1. 准备环境和路径

原数值环境为 Python 3.12.14。依赖版本固定在 `requirements.txt`。使用同一 Python 环境执行输入重建和完整重训；不要加 `python -O`，下游科学断言需要保持启用。

```bash
PAD_PACKAGE_ROOT=/absolute/path/to/PaD_package
PAD_REPRO_ROOT=/absolute/path/to/new_pad_reproduction
PAD_RAW_ROOT=/absolute/path/to/pad_official_sources

python3.12 -m venv /absolute/path/to/pad_refit_env
. /absolute/path/to/pad_refit_env/bin/activate
python -m pip install -r "$PAD_PACKAGE_ROOT/requirements.txt"
```

`PAD_REPRO_ROOT` 必须不存在或为空。请保留原交付包和原实验目录，用新的路径运行复现。原始数据体积大于压缩代码包，完整重训需要取得 manifest 指定的完整 RNA 和两个批次的 counts 文件。

## 2. 从完整官方数据重建输入

```bash
python "$PAD_PACKAGE_ROOT/code/prepare_refit.py" \
  --source-dir "$PAD_PACKAGE_ROOT" \
  --workdir "$PAD_REPRO_ROOT" \
  --raw-dir "$PAD_RAW_ROOT" \
  --download
```

如果官方原始文件已经放在 `PAD_RAW_ROOT`，可省略 `--download`。获取脚本会按封存 manifest 检查文件 SHA256。外部原始数据目录通过符号链接用于新工作目录，后续训练和测试标签提取期间需要保留该目录。

输入重建包括：

- 从完整 K562 RNA H5AD 重建规定的基因表达矩阵，使用包内固定的小型 HGNC、construct 和质量映射，不依赖之后发生变化的在线 HGNC 映射。
- 对 2023、2022 两个原始 counts 文件分别进行 T0-only QC，检查重建审计与原审计一致。
- 按封存 split 生成合法特征和 train/development 标签，held-out 双扰动药物字段不转换为数值。
- 逐文件核对科学输入的 byte hash，并写入 `input_rebuild_audit.json`。任何 hash 不一致都会终止输入重建。

该步骤不运行模型，也不提取测试标签。

## 3. 审查完整命令，再运行

先执行预检。它检查新目录、协议、实现和输入 hashes，然后打印全部命令；不会写新结果、训练模型或重写数值修订。

```bash
python "$PAD_PACKAGE_ROOT/code/refit_all.py" \
  --root "$PAD_REPRO_ROOT" \
  --dry-run
```

正式执行：

```bash
python "$PAD_PACKAGE_ROOT/code/refit_all.py" \
  --root "$PAD_REPRO_ROOT"
```

kernel 任务固定串行，每个任务使用 2 个数值线程。外部基线默认使用 2 个进程，每个进程由其 runner 固定为 1 个数值线程；可加 `--external-jobs 1` 减少并发。这只调整执行并发，不改变 cohort、模型容量、超参数网格或随机种子。

### 执行顺序

| 阶段 | 实际执行和完成条件 |
|---|---|
| 数值等价审计 | 运行 `code/validate_kernel_equivalence.py`，使用合法 train/development 小样本验证分块 kernel 与原 ATR core 的数值等价，生成本次 `audits/kernel_equivalence.json`。 |
| PaD 和内部控制 | 顺序运行 2023 D1→Y2、2023 D2→Y1、2022 D1→Y2、2022 D2→Y1；每个任务重新选择、拟合、保存和重播模型。 |
| 原外部基线 | 运行 `run_external.py` 的四个真实任务，完整保留 EMF、KEMF、NGMC 原数值预算下的 trial、模型和诊断。 |
| 复现数值修订 | 核对四个新 original completion 及其所有输出 hashes，生成明确标注 reproduction 的修订记录。 |
| 外部基线续优化 | 运行 `run_external_converged.py` 的四个任务，使用新修订 SHA；按固定原网格续优化 EMF/KEMF，验证完整性后复用同一次复现运行产生的 NGMC 工件。 |
| 全部预测封存 | 运行 `code/seal_predictions.py --root …`，通过全部检查后写出 `predictions_frozen.json`。任何缺失或不可用的必需结果会阻止封存。 |
| 测试标签提取 | 封存成功后，分别运行 `parp_data/extract_test_targets.py`，写入各批次的 `scoring_targets`。 |
| 固定预测评分 | 运行 `code/score_frozen.py --score`，输出到 `results/frozen_scores`。 |

driver 将每个子命令的标准输出和错误保存到 `logs/refit_all/`，并在 `reproduction_run.json` 中记录阶段、时间、命令、日志 hash 和最终状态。子命令失败时立即停止，不会继续解封或评分。

## 4. 数值修订的 provenance

原 `optimization_amendment_01.json` 绑定了原实验 completion 的摘要，其中包括运行时间等信息。真正重新训练后，这些 completion 摘要必然重新产生，不能把历史 completion 复制过来作为新运行的完成证明。

driver 在新目录内原样保存：

```text
provenance/optimization_amendment_01.original.json
provenance/optimization_amendment_01.original.sha256
```

随后仅更新新目录 `protocol/optimization_amendment_01.json` 的三个字段：

1. `original_run_completion_sha256`：四个本次真实重训 original external completion 的摘要。
2. `created_utc`：本次复现修订的生成时间。
3. `status`：明确标注 `REPRODUCTION ONLY`，说明它不是新独立盲测。

其余字段保持原值，包括 parent protocol、模型类、rank/lambda 网格、原始目标函数、warm-start 规则、5000 步续优化上限、收敛门槛、随机种子和 implementation hashes。原修订中的 `observed_training_diagnostics` 是历史修订理由，继续作为历史信息保存；本次训练诊断位于本次 `results/` 下。

新的修订 SHA 写入 `protocol/optimization_amendment_01.sha256`，并传给续优化 runner。原科学协议 `experiment_protocol.json` 和原发布目录不被修改。新 driver 自身的 SHA 由 `reproduction_run.json` 记录，不添加到或改变原修订固定的科学 implementation 清单。

白化改变优化坐标和非凸优化路径，保持数学目标和模型空间。记录会区分白化坐标与原坐标的梯度，并区分梯度容差与目标变化容差；不会把求解器停止描述为全局最优证明。

## 5. 已存在结果时的处理

以下情况会在训练开始前拒绝运行，包括空的 `scoring_targets` 目录：

- 新目录内已经存在任意 `scoring_targets`。
- 已存在 `predictions_frozen.json`、`reproduction_run.json` 或本 driver 的原修订 provenance 文件。
- `results/` 不为空。
- 输入重建审计缺失、不通过，或输入、协议、实现 hash 不匹配。

当前 driver 不提供跨失败阶段的 `--resume`。失败结果和日志会保留，便于检查；需要再次完整重训时，请用另一个空目录重新执行 `prepare_refit.py`。不要覆盖原实验或删除其完成记录来绕过 fresh-workspace 检查。

## 6. 检查交付结果

完整执行后，新目录中的主要记录为：

| 路径 | 用途 |
|---|---|
| `input_rebuild_audit.json` | 从完整原始数据重建科学输入的 hash 核验。 |
| `audits/kernel_equivalence.json` | 本次分块计算、非排序索引、swap 和保存重播的等价性审计。 |
| `results/kernel_*` | 四个 PaD／内部控制训练任务、冻结预测和数值审计。 |
| `results/external_*` | 原外部数值预算下的真实训练历史。 |
| `results/external_converged_*` | 修订后续优化结果与被验证后复用的本次 NGMC 工件。 |
| `provenance/optimization_amendment_01.original.json` | 原发布数值修订的未改副本。 |
| `protocol/optimization_amendment_01.json` | 只更新允许元数据的本次复现修订。 |
| `predictions_frozen.json` | 全部所需预测、模型和实现通过检查后的封存记录。 |
| `parp_data/{2023,2022}/scoring_targets` | 只在预测封存之后生成的评分标签。 |
| `results/frozen_scores` | 固定预测的最终评分。 |
| `reproduction_run.json` | 完整复现的调度记录、日志 hashes 和完成／失败状态。 |

输入重建要求科学输入 byte-identical。重新训练的时间、运行记录摘要和复现修订摘要会变化；数值等价检查采用明确容差，并保留实际 solver 诊断。是否重现原报告的科学结论应根据本次固定预测评分判断，而不是根据历史模型或历史 completion 是否存在。
