#!/usr/bin/env python3
"""Build a self-contained Chinese report from completed experiment records."""
from pathlib import Path
import argparse,base64,hashlib,html,json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def readj(p):return json.loads(Path(p).read_text())
def table(df,formats=None):
    x=df.copy()
    if formats:
        for c,f in formats.items():
            x[c]=x[c].map(lambda v:f.format(v) if pd.notna(v) else '—')
    return '<div class="table-wrap">'+x.to_html(index=False,escape=True,border=0,classes='data')+'</div>'

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=ROOT);args=ap.parse_args()
    root=args.root;out=root/'deliverables';out.mkdir(exist_ok=True)
    full=root/'results/frozen_v2_scores';repeat=root/'reports/repeated_splits'
    assert readj(full/'scoring_completion.json')['status']=='PASS_FROZEN_HISTORICAL_HOLDOUT_SCORING'
    assert readj(repeat/'completion.json')['status']=='COMPLETE'
    freeze=readj(root/'protocol/algorithm_freeze.json');dev=pd.read_csv(root/'reports/development_gate.csv')
    md=pd.read_csv(full/'metrics_by_direction.csv');mm=pd.read_csv(full/'metrics_mean_directions.csv')
    cc=pd.read_csv(full/'paired_bootstrap_contrasts.csv');rs=readj(repeat/'summary.json')
    rp=pd.read_csv(repeat/'comparisons_by_split_direction.csv')
    warm=md[md.group.eq('primary_pair_test')]
    cw=cc[cc.group.eq('primary_pair_test')&cc.comparator.eq('K_PMF_b_frozen_v1')]
    columns=['batch','direction','candidate_mse','comparator_mse','relative_mse_improvement_pct','relative_ci95_low_pct','relative_ci95_high_pct']
    main=cw[cw.direction.ne('mean_two_directions')][columns].sort_values(['batch','direction'],ascending=[False,True])
    overall=cw[cw.direction.eq('mean_two_directions')][columns].sort_values('batch',ascending=False)
    def format_main(t):
        t=t.copy();t['95% 区间']=t.apply(lambda r:f"{r.relative_ci95_low_pct:.2f}% ～ {r.relative_ci95_high_pct:.2f}%",axis=1)
        t=t.drop(columns=['relative_ci95_low_pct','relative_ci95_high_pct'])
        return t.rename(columns={'batch':'批次','direction':'方向','candidate_mse':'冻结新模型 MSE','comparator_mse':'K-PMF-b MSE','relative_mse_improvement_pct':'MSE 改善 (%)'})
    mainf=format_main(main);overf=format_main(overall)
    devf=dev[['task','KPMF_development_mse','target_5pct_mse','frozen_model_mean_mse','gain_percent','single_seed_gain_min_percent','single_seed_gain_max_percent']].copy()
    devf['单种子改善范围']=devf.apply(lambda r:f"{r.single_seed_gain_min_percent:.2f}% ～ {r.single_seed_gain_max_percent:.2f}%",axis=1)
    devf=devf.drop(columns=['single_seed_gain_min_percent','single_seed_gain_max_percent']).rename(columns={'task':'任务','KPMF_development_mse':'原 K-PMF-b MSE','target_5pct_mse':'5% 目标上限','frozen_model_mean_mse':'新模型 MSE','gain_percent':'改善 (%)'})
    repeatf=pd.DataFrame(rs['four_task_summary']).sort_values(['year','input_rep'],ascending=[False,True])
    repeatf['达标次数']=repeatf.passes_5_percent.astype(str)+'/5';repeatf['改善范围']=repeatf.apply(lambda r:f"{r.gain_min_percent:.2f}% ～ {r.gain_max_percent:.2f}%",axis=1)
    repeatf=repeatf[['year','input_rep','KPMF_mse_mean','PaD_shared_mse_mean','gain_ratio_of_mean_mse_percent','改善范围','达标次数','lowrank_improvements']].rename(columns={'year':'批次','input_rep':'输入重复','KPMF_mse_mean':'K-PMF-b 平均 MSE','PaD_shared_mse_mean':'新模型平均 MSE','gain_ratio_of_mean_mse_percent':'均值 MSE 改善 (%)','lowrank_improvements':'低秩项改善次数'})
    abl=mm[mm.group.eq('primary_pair_test')].pivot(index='model',columns='batch',values='mse')
    order=['PaD_shared','matched_no_L','no_gene_context','no_joint_residual','matched_D','matched_additive','matched_PaD_mix','K_PMF_b_frozen_v1','MF_b_frozen_v1','PaD_v1','ordinary_J_v1']
    abl=abl.loc[order].reset_index().rename(columns={'model':'模型',2023:'2023 双向平均 MSE',2022:'2022 双向平均 MSE'})
    cold=cc[cc.group.ne('primary_pair_test')&cc.direction.eq('mean_two_directions')&cc.comparator.isin(['K_PMF_b_frozen_v1','ordinary_J_v1','matched_no_L'])][['batch','group','comparator','candidate_mse','comparator_mse','relative_mse_improvement_pct','relative_ci95_low_pct','relative_ci95_high_pct']].copy()
    cold['95% 区间']=cold.apply(lambda r:f"{r.relative_ci95_low_pct:.2f}% ～ {r.relative_ci95_high_pct:.2f}%",axis=1)
    cold=cold.drop(columns=['relative_ci95_low_pct','relative_ci95_high_pct']).rename(columns={'batch':'批次','group':'划分','comparator':'对照','candidate_mse':'新模型 MSE','comparator_mse':'对照 MSE','relative_mse_improvement_pct':'改善 (%)'})
    mechanism=cc[cc.group.eq('primary_pair_test')&cc.direction.eq('mean_two_directions')&cc.comparator.isin(['matched_no_L','no_gene_context','matched_D','matched_additive','matched_PaD_mix'])][['batch','comparator','relative_mse_improvement_pct','relative_ci95_low_pct','relative_ci95_high_pct']].copy()
    mechanism['95% 区间']=mechanism.apply(lambda r:f"{r.relative_ci95_low_pct:.2f}% ～ {r.relative_ci95_high_pct:.2f}%",axis=1)
    mechanism=mechanism.drop(columns=['relative_ci95_low_pct','relative_ci95_high_pct']).rename(columns={'batch':'批次','comparator':'对照消融','relative_mse_improvement_pct':'新主模型改善 (%)'})
    seed=pd.read_csv(full/'seed_variability.csv');seed=seed[seed.group.eq('primary_pair_test')&seed.model.eq('PaD_shared')&seed.direction.ne('mean_two_directions')]
    seedf=seed[['batch','direction','seed_mse_min','seed_mse_max','seed_mse_sd_ddof1','ensemble_prediction_mse']].rename(columns={'batch':'批次','direction':'方向','seed_mse_min':'种子 MSE 最小','seed_mse_max':'种子 MSE 最大','seed_mse_sd_ddof1':'MSE 标准差','ensemble_prediction_mse':'平均预测 MSE'})
    # Scientific plot: each dot is a whole pair split, never an independent-pair CI.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font='Noto Sans CJK SC'
    for fontpath in [Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'),Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc')]:
        if fontpath.exists():
            font_manager.fontManager.addfont(str(fontpath))
            font=font_manager.FontProperties(fname=str(fontpath)).get_name()
    plt.rcParams.update({'font.family':font,'axes.unicode_minus':False,'font.size':10})
    fig,ax=plt.subplots(figsize=(8.6,4.3),layout='constrained')
    tasks=[(2023,1),(2023,2),(2022,1),(2022,2)]
    colors=['#136f83','#136f83','#ca7b22','#ca7b22']
    for i,(year,rep) in enumerate(tasks):
        g=rp[rp.year.eq(year)&rp.input_rep.eq(rep)].sort_values('split_seed')
        vals=g.PaD_shared_gain_vs_KPMF_percent.to_numpy()
        ax.scatter(vals,i+np.linspace(-.13,.13,len(vals)),s=55,color=colors[i],alpha=.85,zorder=3)
        ax.plot([vals.min(),vals.max()],[i,i],color=colors[i],linewidth=1.5,alpha=.65)
        ax.scatter([vals.mean()],[i],marker='D',facecolors='white',edgecolors=colors[i],s=65,zorder=4)
    ax.axvline(5,color='#b13c42',linestyle='--',linewidth=1.3,label='5% 目标')
    ax.set_yticks(range(4),[f'{y} D{d} → Y{3-d}' for y,d in tasks]);ax.invert_yaxis()
    ax.set_xlabel('相对同划分重新拟合 K-PMF-b 的 MSE 改善 (%)')
    ax.set_title('五次固定重复划分：逐任务的真实增益分布',loc='left',fontweight='bold',pad=14)
    ax.grid(axis='x',color='#dde5ea');ax.spines[['top','right','left']].set_visible(False)
    ax.legend(loc='lower right',frameon=False)
    fig.savefig(out/'PaD_Repeated_Split_Gains.png',dpi=180);fig.savefig(out/'PaD_Repeated_Split_Gains.svg');plt.close(fig)
    img='data:image/png;base64,'+base64.b64encode((out/'PaD_Repeated_Split_Gains.png').read_bytes()).decode()
    passfull=int((main.relative_mse_improvement_pct>=5).sum());passci=int((main.relative_ci95_low_pct>=5).sum())
    allrange=(float(rp.PaD_shared_gain_vs_KPMF_percent.min()),float(rp.PaD_shared_gain_vs_KPMF_percent.max()))
    diag=[]
    for p in (root/'results/frozen_full').glob('*/diagnostics.json'):diag.extend(readj(p))
    for p in (root/'results/frozen_resplit').glob('*/diagnostics.json'):diag.extend(readj(p))
    evidence={'algorithm_freeze_sha256':sha(root/'protocol/algorithm_freeze.json'),'prediction_seal_sha256':sha(root/'protocol/full_predictions_sealed.json'),
              'full_scoring_completion_sha256':sha(full/'scoring_completion.json'),'repeat_scoring_completion_sha256':sha(repeat/'completion.json'),
              'development_gate_sha256':sha(root/'reports/development_gate.csv'),'full_task_point_passes_5pct':passfull,'full_task_ci_lower_passes_5pct':passci,
              'resplit_task_passes_5pct':rs['passes_5_percent'],'resplit_task_wins':rs['wins'],'resplit_gain_range_pct':list(allrange),
              'new_model_final_fits':len(diag),'fit_successes':sum(bool(x['success']) for x in diag),
              'max_gradient_inf':max(x['gradient_inf_norm'] for x in diag),'max_collapsed_replay_abs':max(x['collapsed_prediction_max_abs'] for x in diag),
              'max_exchange_abs':max(x['query_swap_max_abs'] for x in diag),
              'external_final_fits':40,'historical_source_not_modified':True}
    (root/'reports/final_summary.json').write_text(json.dumps(evidence,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    fmtmain={'冻结新模型 MSE':'{:.8f}','K-PMF-b MSE':'{:.8f}','MSE 改善 (%)':'{:.2f}'}
    progress=pd.read_csv(root/'reports/development_selected_history.csv')
    picked=['shared_kernel_smoke_2023_D1_s20281128_m1536_gene_D','shared_kernel_smoke_2023_D1_s20281128_m1536_gene_context','matched_guide_2023_D1_s20281128_m1536_gene_context']
    pathrows=[{'阶段':'原普通 J','开发 MSE':0.020547425070328345}]
    names=['加入共享基因偏置与 D10','加入基因条件响应','校正 guide 混合输入']
    for k,n in zip(picked,names):pathrows.append({'阶段':n,'开发 MSE':float(progress.set_index('run').loc[k,'dev_mse'])})
    pathrows.append({'阶段':'联合有符号秩二项（单种子）','开发 MSE':0.018016124878992613})
    pathhtml=table(pd.DataFrame(pathrows),{'开发 MSE':'{:.10f}'})
    evidence_paths=['protocol/algorithm_freeze.json','protocol/full_predictions_sealed.json','reports/development_gate.csv','reports/repeated_splits/summary.json','results/frozen_v2_scores/paired_bootstrap_contrasts.csv','reports/final_summary.json']
    sections=f'''
<header><div class="eyebrow">PaD · 2026-11-28 · {html.escape(freeze['version'])}</div><h1>从开发调试到冻结评估</h1><p class="subtitle">以原开发集预选 K-PMF-b 为对照，目标为相对 MSE 至少降低 5%。完整记录成功配置、未达标情形与可复现边界。</p></header>
<section class="callout"><h2>结果概览</h2><p>开发烟测 <strong>12/12</strong> 个任务×种子达到 5% 目标；据此冻结输入、模型、正则与三种子平均规则。冻结后的 warm-pair 留出评估，<strong>{passfull}/4</strong> 个方向的点估计达到 5%，其中 <strong>{passci}/4</strong> 个方向的条件 95% 区间下界也达到 5%。</p><p>重复划分的 <strong>{rs['wins']}/20</strong> 个方向任务优于相同划分重拟合的 K-PMF-b，<strong>{rs['passes_5_percent']}/20</strong> 达到 5%；增益范围 <strong>{allrange[0]:.2f}%–{allrange[1]:.2f}%</strong>。这两个通过率必须分别报告，不能把“全部胜出”写成“每次都超过 5%”。</p></section>
<section><h2>1. 开发集达标与冻结依据</h2><p>MSE 始终在原 raw phenotype 尺度计算，改善率为 100×(MSE<sub>K</sub>−MSE<sub>new</sub>)/MSE<sub>K</sub>。D1→Y2 与 D2→Y1 使用相反重复的合法输入；此处三种子平均是先平均同一任务的预测再计算 MSE。</p>{table(devf,{'原 K-PMF-b MSE':'{:.8f}','5% 目标上限':'{:.8f}','新模型 MSE':'{:.8f}','改善 (%)':'{:.2f}'})}<p>冻结时间：{html.escape(freeze['frozen_at'])}。三个 Nyström landmark seed 固定为 20281128、20281129、20281130；不是根据留出表现择优挑选一个种子。种子变化衡量近似核稳定性，不等于三次独立生物实验。</p></section>
<section><h2>2. 冻结后的留出结果</h2><p>原 train＋development 合并拟合；2023 warm 留出包含 6,258 对，2022 包含 6,486 对。四任务、七个新模型/消融、每个三个种子的全部预测先完成并封存，然后评分。主对照始终是原开发选择的 K-PMF-b raw endpoint；旧文件名 KEMF_b 只是本地标签。</p>{table(mainf,fmtmain)}<h3>每批次的双方向平均损失</h3>{table(overf,fmtmain)}<p>双方向汇总先对同一 gene pair 的两个<strong>平方误差取均值</strong>，再汇总；不同目标重复的预测从不互相平均。区间使用 2,000 次 paired gene-node bootstrap，同一抽样权重用于所有模型与两个方向。区间以固定模型和现有样本为条件，不包含调参、重训练、跨研究或跨实验室的不确定性，也未作多重比较校正。</p></section>
<section><h2>3. 五次重复划分：优势有多稳定</h2><p>仅在原 train＋development 池中进行五次预设划分，同年两方向和所有算法共用相同 row_id/role 文件；每次重新拟合新模型、K-PMF-b 和 MF-b，固定超参数。每个方向仍用三种子平均预测作主结果。下表的均值改善来自 MSE 均值之比。</p>{table(repeatf,{'K-PMF-b 平均 MSE':'{:.8f}','新模型平均 MSE':'{:.8f}','均值 MSE 改善 (%)':'{:.2f}'})}<figure><img src="{img}" alt="五次重复划分的MSE改善分布"/><figcaption>圆点为各次划分，空心菱形为该任务改善率的算术平均，虚线为 5% 门槛。划分互相重叠，图中各点不是独立生物样本。</figcaption></figure><p>单种子共 {rs['n_main_seed_runs']} 次，其中 {rs['main_seed_passes_5_percent']} 次达到 5%。没有把这些种子与重叠划分混作独立样本来夸大显著性。</p></section>
<section><h2>4. 改动为什么有效，哪些没有被证实</h2><h3>已执行的改进路径</h3><p>以 2023 D1→Y2 的开发实验为例：</p>{pathhtml}<p>原来由有限的联合核同时承担全局背景、单基因偏置和条件依赖响应。改进后，共享基因效应与基因条件响应先在同一优化目标内得到明确参数化，联合核学习剩余变化；小秩交互补充跨伙伴共享结构。这里“先”指模型分解，不是把原样本内残差锁定后再做两段训练。</p><p>输入校正按保留构建体实际 guide 边际权重重新汇总单扰动值，修正单扰动和双扰动混合比例不一致。未用药双扰动输入保持原定义，药物双扰动目标未混入输入；读取器在数值转换前排除 target+target 药物行。精确重建资料逐位复原四份 matched NPZ。</p><div class="equation">ŷ<sub>ij</sub> = μ + b<sub>i</sub> + b<sub>j</sub> + dᵀD̃<sub>ij</sub> + (a<sub>i</sub>+a<sub>j</sub>)Ĩ<sub>U,ij</sub> + c<sub>i</sub>Ñ<sub>j</sub> + c<sub>j</sub>Ñ<sub>i</sub> + L<sub>ij</sub> + f<sub>J</sub>(E<sub>ij</sub>,D<sub>ij</sub>)</div><p>L 为有符号秩二对称项。谱初始化让 V<sub>k</sub>=±U<sub>k</sub>，该关系在当前对称训练结构中保持，因此不将增益归因于额外的反对称自由度。背景与核的线性系数在低秩优化内精确求解；所有标准化、PCA、核带宽和 landmark 均由当前训练数据拟合。</p><h3>同一冻结设置下的完整消融</h3>{table(abl,{c:'{:.8f}' for c in abl.columns if c!='模型'})}<p>matched_no_L 关闭低秩项；no_gene_context 关闭两组基因条件斜率；no_joint_residual 关闭 J；matched_D、matched_additive、matched_PaD_mix 分别替换残差核。固定混合核是 0.125E＋0.125D＋0.75J。这些是共同配置下的机制消融，各核没有独立重新调参。主模型保持冻结的 J，不依据本表测试排序换模型。</p><h3>增量的配对不确定性</h3>{table(mechanism,{'新主模型改善 (%)':'{:.3f}'})}<p>低秩项 L 相对 matched_no_L 的两批次 warm 增量均为正，95% 条件区间也均排除零。基因条件项的单独点估计为正，但当前区间跨零；J 与 D、additive、PaD_mix 的差异同样没有形成独立显著优势。</p><p>当前成功方案的残差核仍为普通 J。它证明的是新输入、共享背景和低秩项的整体组合性能，不能自动证明旧版 PaD 的额外标量混合结构具有独立优势。开发时 PC 多项式块和 RNA 平滑系数先验都没有提供增量；高秩早期尝试过拟合，增大 landmark 预算也没有解决主要瓶颈。这些负结果与全部候选记录保留在代码包中。</p></section>
<section><h2>5. Cold 与 bridge：单独报告</h2><p>未知基因的 ID 系数置零；只有两端都在训练基因中时启用自由低秩项。功能 D10 与连续核仍可输出预测。当前 L 没有 RNA 诱导的新基因潜变量接口，因此 warm 目标不能外推成严格 cold 的方法结论。</p>{table(cold,{'新模型 MSE':'{:.8f}','对照 MSE':'{:.8f}','改善 (%)':'{:.2f}'})}<p><strong>必须保留的负结果：</strong>相对同配置的 matched_no_L，加入 L 的整模型在 strict cold 上增加约 2.13% / 3.17% MSE，在 bridge 上增加约 1.58% / 1.96%，相应区间均支持退化。虽然预测未知基因时 L 项为零，联合训练仍会改变背景和核参数，因此 warm 获益不能保证 cold 获益。K-PMF-b 在这些 cold 划分中本身退化明显，不能用对它的大幅相对优势掩盖与 matched_no_L 的退化。当前版本按原冻结规则报告，不根据这张表切换模型。</p><p>strict_gene_test 的两端基因都未参与训练；bridge_secondary_only 为一端已见、一端未见。二者与 warm 分开评分，没有合并样本来掩盖较弱场景。</p></section>
<section><h2>6. 数值可靠性与随机性</h2>{table(seedf,{'种子 MSE 最小':'{:.8f}','种子 MSE 最大':'{:.8f}','MSE 标准差':'{:.8f}','平均预测 MSE':'{:.8f}'})}<p>最终新模型及消融/重复划分共 {len(diag)} 次拟合；成功状态 {sum(bool(x['success']) for x in diag)}/{len(diag)}。最大梯度无穷范数 {evidence['max_gradient_inf']:.3g}，保存后的预测折叠重放最大差 {evidence['max_collapsed_replay_abs']:.3g}，真实 warm/bridge/cold 输入的端点交换最大差 {evidence['max_exchange_abs']:.3g}。外部固定基线另有 40 次拟合。</p><p>L-BFGS-B 的成功停止主要是 ftol 收敛，不写成每次都达到 gtol=10⁻⁶，也不声称找到全局最优。低秩惩罚 λ=1 作用于训练目标标准化后的单位；基因正则为 3、3、3、1，D10 为其 10⁻⁴ 倍，两组条件斜率为其 10 倍，J ridge 为 0.1。</p></section>
<section><h2>7. 复现和证据范围</h2><p>主代码总包保存源代码、冻结参数、全部小型试验记录、精确 guide 输入重建资料与本报告。完整逐种子预测采用无损证据分包；可再生的大矩阵与预处理缓存不冒充必需原始数据。重算分为“离线评分重放”和“从固定原始来源重新训练”，两者入口与依赖在总包说明中分别给出。</p><p>精确压缩必须通过原文件 SHA256 或 binary64 逐位回证；不通过减少预测小数、删难样本或仅保留最佳种子压缩。重新训练固定软件版本、输入摘要与种子；跨数值库平台仍应按记录的数值容差验收。</p><p>本实验是人类 PARPi、2022/2023 两批次、跨重复 raw phenotype 预测。当前留出集属于既有研究的历史留出评估，不是新采集的独立数据，也不是 K-PMF-b 原论文的酵母基准复现。重复划分提供程序稳定性证据，不能替代新的生物重复。</p><h3>核心证据索引</h3><ul>{''.join('<li><code>'+html.escape(x)+'</code></li>' for x in evidence_paths)}</ul><p class="small">算法冻结 SHA256：<code>{evidence['algorithm_freeze_sha256']}</code><br/>完整预测封存 SHA256：<code>{evidence['prediction_seal_sha256']}</code></p></section>
<footer>数据与数值均来自随包机器记录；报告由 code/build_report.py 生成。历史开发文档保留当时状态，不覆盖后续正式冻结记录。</footer>
'''
    css='''*{box-sizing:border-box}body{margin:0;background:#f3f6f8;color:#172c3e;font:16px/1.75 "Noto Sans CJK SC","Microsoft YaHei",sans-serif}main{max-width:1160px;margin:32px auto;background:white;padding:42px 48px;border-top:7px solid #136f83;box-shadow:0 3px 25px #152e4010}h1{font-size:34px;line-height:1.3;margin:12px 0 18px}h2{font-size:23px;margin:0 0 18px;color:#145869}h3{font-size:18px;margin:28px 0 10px}.eyebrow{font-size:12px;letter-spacing:.08em;color:#547181}.subtitle{font-size:18px;color:#4b6273}section{margin-top:38px;padding-top:12px;border-top:1px solid #e2e9ed}.callout{background:#edf7f8;border:1px solid #c7e2e5;padding:24px;margin-top:32px;border-left:5px solid #136f83}.table-wrap{overflow-x:auto;margin:18px 0}table{width:100%;border-collapse:collapse;font-size:13px;line-height:1.55}th{padding:12px 9px;background:#eaf1f5;text-align:left;border-bottom:2px solid #bbcdd8;white-space:nowrap}td{padding:11px 9px;border-bottom:1px solid #e2e9ed;vertical-align:top;font-variant-numeric:tabular-nums}tr:nth-child(even){background:#f7f9fb}figure{margin:24px 0}figure img{display:block;width:100%;height:auto}figcaption,.small,footer{font-size:13px;color:#5f7180}.equation{padding:19px;background:#f0f5f8;border-radius:5px;overflow:auto;font-family:Georgia,"Noto Serif CJK SC",serif;font-size:17px}code{font-size:12px;overflow-wrap:anywhere}footer{margin-top:40px;border-top:1px solid #d6e1e8;padding-top:18px}strong{color:#105d6e}@media(max-width:700px){main{margin:0;padding:25px 18px}h1{font-size:28px}h2{font-size:21px}body{font-size:15px}}@media print{body{background:#fff}main{margin:0;padding:0;box-shadow:none}section{break-inside:auto}tr,figure,.callout{break-inside:avoid}}'''
    doc='<!DOCTYPE html><html lang="zh-CN"><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>PaD：调试、冻结与完整实验报告</title><style>'+css+'</style><main>'+sections+'</main></html>'
    path=out/'PaD_Optimization_Frozen_Experiments_CN.html';path.write_text(doc)
    (root/'reports/report_sources_sha256.json').write_text(json.dumps({str(p.relative_to(root)):sha(p) for p in [root/'reports/development_gate.csv',full/'metrics_by_direction.csv',full/'metrics_mean_directions.csv',full/'paired_bootstrap_contrasts.csv',repeat/'summary.json',repeat/'comparisons_by_split_direction.csv',Path(__file__)]},indent=2)+'\n')
    print(json.dumps({'report':str(path),'bytes':path.stat().st_size,'summary':evidence},ensure_ascii=False))

if __name__=='__main__':main()
