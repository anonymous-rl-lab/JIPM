"""Summarize every sealed scenario; no selection, refitting or reference change."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent


def main():
    results=ROOT/'results'
    summary=json.loads((results/'simulation_summary.json').read_text())
    sim=pd.read_csv(results/'WT_marginal_simulation_probes.csv')
    use=sim[sim.scenario.eq('current_sparse')&~sim.missing]
    g=use.groupby('readout').agg(sim_mean=('generated_mean_cp10k','mean'),
        target_mean=('known_mean_cp10k','first'),sim_detection=('generated_detected','mean'),
        observed_detection=('observed_original_WT_detected','first'),n=('n','first'))
    g['relative_mean_error']=(g.sim_mean-g.target_mean)/g.target_mean
    g['detection_fraction_error']=(g.sim_detection-g.observed_detection)/g.n
    g.to_csv(results/'WT_marginal_fit_diagnostic.csv')
    fit=dict(readouts=len(g),median_absolute_relative_mean_error=float(abs(g.relative_mean_error).median()),
        max_absolute_relative_mean_error=float(abs(g.relative_mean_error).max()),
        mean_absolute_detection_fraction_error=float(abs(g.detection_fraction_error).mean()),
        max_absolute_detection_fraction_error=float(abs(g.detection_fraction_error).max()),
        simulated_vs_observed_mean_correlation=float(g.sim_mean.corr(g.target_mean)),
        qualification='Moment-fit and post-simulation diagnostic only; no parameter was changed based on these discrepancies.')
    (results/'WT_marginal_fit_summary.json').write_text(json.dumps(fit,indent=2)+'\n')
    rows=[]
    labels={'ideal_dense':'高精度正对照','current_sparse':'当前稀疏度',
        'depth_x10':'有效UMI深度×10','cells_x10':'细胞数×10',
        'depth_x10_cells_x10':'有效UMI深度×10＋细胞数×10',
        'depth_x10_cells_x10_missing10pct':'上述双增加＋独立10%读出缺失',
        'current_sparse_all_null':'当前稀疏度、全部等效负对照'}
    for item in summary['scenarios']:
        rate=item['mean_directional_coverage']
        acc=item['conditional_accuracy_pooled']
        rows.append(f"{labels[item['scenario']]}：单向真值{item['total_one_way_truth']}，判出{item['total_resolved']}，覆盖{'NA' if rate is None else f'{100*rate:.3f}%'}，已判正确率{'NA' if acc is None else f'{100*acc:.1f}%'}，错误方向{item['total_wrong']}。")
    txt='''PaD 固定参考流程的已知真值模拟基准
日期：2026-11-26

本基准只检验“外部RNA参考流程能否恢复已知方向”，不检验PaD/AJ预测准确率。没有读取任何模型预测，也没有用预测方向生成真值。真实386对、原参考代码与封印均未改动。

一、事前固定的设计
共7个场景，各10个固定seed；每seed386对，完整1544项效应/等效Holm family保留。主δ=.5 log2、α=.05、最低细胞数/检出数与旧参考完全一致。
每个非null family先独立随机分配97个A→B、97个B→A、96个双向效应、96个双向等效。单向/双向的实质效应为相对RNA均值2倍或0.5倍，等效方向为1倍。真值在任何计数采样之前写入。每场景合计1940个单向真值；全null场景没有单向真值，因此覆盖率NA。

二、如何保证计数、归一化和真值一致
仅使用已经揭示的Control WT细胞，估计每个读出相对丰度均值q与方差，并读取完整UMI深度和各删除组细胞数量。未使用删除后的跨基因表达效应。
令Y=count/L、h=E(1/L)，在表达比例Q与library L独立的模型下，Var(Y)=q(1−q)h+(1−h)Var(Q)。据此扣除计数采样方差，负的剩余估计置0。
每个细胞的Q=c×Beta，其中c=1/(2×67)，参数匹配E(Q)=q和估计Var(Q)。67个目标比例之和始终≤.5，剩余为其他全部endogenous RNA背景。对67个目标与该背景一起进行完整Multinomial计数，所有计数和等于该细胞完整library。
因此E(count/L)=q精确成立，2倍/0.5倍/1倍真值定义在归一化相对RNA上，不会由背景重新归一化改变。所有变异参数均在固定有界Beta支持范围内；没有按模拟结果裁剪比例或改标签。

WT有4个零基线读出：ITC1、YTA7、KTI12及SET4。前三者是已查明的复合注释障碍，SET4只是WT中零而非所有细胞零。现实模拟场景为这些模拟基因独立借用可测WT边际作为潜在参数，同时全部标为不可测，保留在family；不声称恢复了这4个真实基因表达。高精度正对照全部可测。
额外10%缺失场景在剩余可测读出中独立抽取7个，采用缺失标记而非测得零，全部相关claims仍保留。

三、高精度正对照与现实匹配场景
理想正对照目标均值20 CP10K、潜在CV²=.02、每WT/删除组400细胞、每细胞完整20000 UMI。它不是当前样本量的现实复现，而是检验流程在清楚答案下是否工作。
现实场景保持WT边际与原每删除组细胞数；仅按事前计划单独或同时增加有效UMI深度和细胞数。细胞数增加时WT数也同比增加。深度×10指每细胞可计数的有效UMI×10，不承诺实际增加10倍测序reads即可实现；细胞增加也不是增加独立培养重复。

四、全部预定结果
'''+'\n'.join(rows)+'''

所有7场景均未出现错误的实质效应主张或错误的等效主张；缺失读出没有得到支持的主张，fail-safe通过。理想正对照1940个单向真值全部恢复且正确，预定工程验收通过。
当前稀疏度即使注入明确的2倍/0.5倍真效应，仍未得到完整方向。这支持“测量可辨识度不足”的诊断。仅增加有效UMI深度10倍仍为0；只增加细胞10倍仅2条；两者同时增加才恢复523/1940，约26.96%。叠加读出缺失后为390/1940，约20.10%。不能据此保证真实实验会达到相同覆盖率。

五、Monte Carlo与拟合范围
深度×10且细胞×10的seed-level平均方向覆盖率约26.96%，以10个独立seed计算的近似t区间为25.06%–28.86%；加缺失后20.10%，区间18.59%–21.62%。
边界结果0或100%时，样本内标准误为0不表示真实误差率已被证明为0。10个family均未见false claim时，其family错误概率的双侧95%精确二项上界仍约30.85%；此计算量不能认证5%FWER。尤其当前真值为±1或0，远离±.5判定边界；这是工程正/负对照，不是最不利边界条件的统计校准。
WT边际拟合的63个可测读出：模拟平均值与实测均值相关约0.9988；逐基因均值绝对相对误差中位约2.73%，检出比例绝对误差平均约0.44个百分点。参数未据这些诊断重新调节。
本模型只匹配WT边际、深度分布和组细胞数，没有保留真实基因共表达、亚群结构、培养间差异或真实删除效应分布。每个seed的细胞是模型条件下的抽样，不构成缺失的生物重复。

六、可下的结论
固定参考流程已通过高精度工程正对照；与当前数据边际相配的稀疏计数足以让真实已知方向仍全部未决；观测能力的增加会恢复一部分答案。这一层与PaD方向预测是否正确必须分开。不能由参考流程通过，推出PaD/AJ的科学主张或新关系迁移已经成立。

主要文件：simulation_protocol.json、simulation_protocol_seal.json、run_reference_simulation.py、results/simulation_summary.json、seed_level_metrics.csv、all_direction_claims.csv.gz、all_pair_reference_calls.csv.gz、WT_marginal_fit_summary.json。
'''
    (ROOT/'Reference_Simulation_Report_20261126.txt').write_text(txt)
    package=[p for p in ROOT.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='reference_artifact_manifest.json']
    manifest={str(p.relative_to(ROOT)):dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in package}
    (ROOT/'reference_artifact_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(dict(report=str(ROOT/'Reference_Simulation_Report_20261126.txt'),fit=fit,files=len(package),bytes=sum(x['bytes'] for x in manifest.values())),indent=2))


if __name__=='__main__':main()
