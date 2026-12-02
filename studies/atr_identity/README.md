# ATR RNA 档案与稳定基因代号

本模块使用 ATR 原有的 178 个已见亲本和 15,750 个留出组合，比较真实 RNA 档案与五个固定的基因级置换。对于每种映射，在两个重复方向、两个五折分区中分别拟合同步对称化和分别对称化两个联合核。每臂每折独立比较 36 组配置。评价包括总体 MSE、亲本共有误差和剔除亲本共有误差后的组合残差，并对同一面板进行 2,000 次配对基因重加权。

| 重复方向 | 真实 RNA 总 MSE（分别／同步） | 置换平均总 MSE（分别／同步） | 真实 RNA 组合残差（分别／同步） | 置换平均组合残差（分别／同步） |
|---|---|---|---|---|
| 1→2 | 0.075252／0.071942 | 0.079164／0.074567 | 0.072423／0.071121 | 0.075207／0.073506 |
| 2→1 | 0.067132／0.065063 | 0.070534／0.067152 | 0.065249／0.064411 | 0.068148／0.066563 |

保留同步对应后，真实 RNA 在两方向的绝对误差都低于每个置换。把分别对称化 MSE 减去同步对称化 MSE，五种代号下的平均差值达到真实映射下该差值的 138.9% 和 163.5%。此比例衡量指定模型之间的误差差值。两种比较揭示了真实表达档案的预测价值和稳定身份对模型结构对照的作用。

从总包根目录运行以下命令。先恢复并校验共享输入，再在本模块目录运行各模式。每个模式使用新的输出目录。加 `--base-root PATH` 可显式选择总包根目录。所需依赖为 Python 3、NumPy、pandas、SciPy 和 threadpoolctl。命令离线运行。

```sh
python reproduce.py prepare
cd studies/atr_identity
python reproduce.py verify
python reproduce.py replay --work /tmp/jipm_atr_replay
python reproduce.py sample --work /tmp/jipm_atr_check --threads 2
python reproduce.py refit --work /tmp/jipm_atr_full_refit --workers 1 --threads 2
```

`replay` 从总包的共享 ATR 数据提取原始实测输入、真实 RNA 的 20 个原拟合及评分目标。随后重新生成置换表，检查真实表型的亲本信息和表达档案的供体身份，恢复五套置换的全部 100 个双臂逐折预测、原始训练记录及验证损失。以独立稀疏最小二乘解法检查全部 48 个总体误差与组合残差点估计。三张结果表 `partition_mse.tsv`、`mapping_mse.tsv`、`effect_contrasts.tsv` 位于输出目录的 `results/`。100 个置换的逐模型预测、原始内层超参数网格和来源核验记录位于 `fits/`。真实档案的同类信息在 `studies/correspondence/atr/fair/out/`。

`sample` 用实际训练输入重新拟合第一套置换的首个双臂外折，检查全部 72 项内层损失、6,300 个预测值及选定参数。`refit` 对全部 120 个双臂外折重训，再运行同口径评分。单个完整重训任务需要较多内存，默认每次拟合一个外折。

`sealed/held_out_predictions.npz` 仅保存新增置换的原始 float64 连续表型预测，并从真实拟合恢复相同的行标识和实验记录。`sealed/fit_records.json.xz` 逐折保留原内层网格、参数和输出签名。`reference/` 含原评分表、独立复算参照及抽样重训核验。协议、置换、预先固定的种子在 `protocol/`。真实映射、软件依赖和原实验输入沿用总包的 `base/trio/atr/`、`base/engine/studies/atr_v3/` 和 `studies/correspondence/atr/`。
