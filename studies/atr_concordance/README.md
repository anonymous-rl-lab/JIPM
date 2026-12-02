# ATR 同一组合的两个重复方向

本模块复现 ATR 亲本对应检验的重复方向一致性。对每个 ATR 留出组合，分别计算同步保留亲本对应相对分别对称化的平方误差降低量。先在每条预测上计算误差差，再平均同一组合、同一重复方向的两套外部分折。最后逐组合核对两个重复方向的符号。全部 15,750 个组合中，两方向均改善 4,436 个，两方向均变差 3,543 个，一好一坏 7,771 个，出现零差的组合为 0 个。两个重复方向共享基因和组合。

```bash
python reproduce.py concordance --out /tmp/jipm-concordance
```

统一入口同时导出所有 ATR 组合编号与两个分差。以冻结预测为起点，仅依赖 Python 标准库、NumPy 及 `Diagnostics/sealed_inputs.npz`。统一入口从随包预测账本恢复并校验该文件。原始预测的拟合程序在 `studies/correspondence/atr/` 中。默认复核结果写入 `atr_repeat_concordance.tsv`。

`review_counts.tsv` 摘录自既有文件 `JIPM_v46_Scientific_Review_CN.md` 中“ATR 提供了最干净的一项科学进展”下的三行结果。评审原件 SHA-256 为 `738b056cba437fe8d991667f46cfeaf763aed1e4a8f1c7faf2b2eddeb5c8d2ec`。其中两行 PARPi 记录仅为既有连续表型误差的参考摘录，此处执行及统计均只使用 ATR 记录。
