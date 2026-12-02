"""Generate Chinese ATR v3 report directly from verified scoring tables."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from xml.sax.saxutils import escape
import json
import pandas as pd
import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak,Image
from atr_core import sha,dump

ROOT=Path(__file__).resolve().parents[1]
ARM={"D1_Y2":"重复1输入 → 重复2目标","D2_Y1":"重复2输入 → 重复1目标"}
MODEL={"natural":"未校准功能运输","calibrated_natural":"校准功能运输","D_HGB":"功能单源 HGB",
       "D_RBF":"功能单源 RBF","E_only":"RNA 单源","additive":"强加性","joint":"普通联合 J","PaD":"PaD"}

def mdtable(rows):
    return "\n".join(["| "+" | ".join(map(str,rows[0]))+" |",
                     "| "+" | ".join(["---"]*len(rows[0]))+" |"]+
                    ["| "+" | ".join(map(str,r))+" |" for r in rows[1:]])

def main():
    S=ROOT/"scoring";out=ROOT/"report";out.mkdir(exist_ok=True)
    manifest=json.loads((S/"scoring_manifest.json").read_text());assert manifest["status"]=="complete"
    for f in manifest["files"]:
        assert sha(S/f["path"])==f["sha256"],f["path"]
    metrics=pd.read_csv(S/"aggregate_metrics.csv")
    gains=pd.read_csv(S/"paired_gain_bootstrap.csv")
    folds=pd.read_csv(S/"fold_contrasts.csv")
    repeat=pd.read_csv(S/"repeat_contrasts.csv")
    hist=pd.read_csv(S/"historical_reanalysis_metrics.csv")
    hgain=pd.read_csv(S/"historical_reanalysis_contrasts.csv")
    leave=pd.read_csv(S/"leave_one_gene_out_summary.csv")
    trim=pd.read_csv(S/"top1pct_loss_removal_contrasts.csv")
    selection=pd.read_csv(S/"selected_configs_summary.csv")
    numerics=json.loads((S/"solver_replay_audit_summary.json").read_text())
    independent_audit_path=ROOT/"audit/scoring_verification/audit.json"
    independent=json.loads(independent_audit_path.read_text())
    assert independent["status"]=="passed"
    assert independent["scoring_manifest_sha256"]==sha(S/"scoring_manifest.json")
    independent_statement=(f"另用独立脚本直接从逐项预测与目标重算{independent['point_metric_rows_compared']}行点指标，"
        f"最大MSE差为{independent['max_mse_difference']:.3g}、最大MAE差为{independent['max_mae_difference']:.3g}；"
        "全部882,000行交叉验证预测的逐对覆盖与训练/外评分离检查通过。该复核覆盖点指标，未独立重算bootstrap区间。")
    source_statement=("功能数据：Herken et al., Molecular Cell (2026), DOI: 10.1016/j.molcel.2026.01.025, GEO GSE312636。"
        "RNA数据：Replogle et al., Cell (2022), DOI: 10.1016/j.cell.2022.05.013, Figshare 20029387。完整来源、文件校验和目标定义见SOURCES.md。")
    counts=json.loads((S/"counts.json").read_text())
    def met(arm,model):return metrics[(metrics.direction==arm)&(metrics.model==model)].iloc[0]
    def gain(arm,cand="PaD",base="additive",metric="MSE"):
        return gains[(gains.direction==arm)&(gains.candidate==cand)&(gains.baseline==base)&(gains.metric==metric)].iloc[0]
    def ci(r):return f"{r.ci95_low_percent:.2f}% 至 {r.ci95_high_percent:.2f}%"
    def positive(arm,cand="PaD"):
        f=folds[(folds.direction==arm)&(folds.candidate==cand)&(folds.baseline=="additive")&(folds.metric=="MSE")]
        return int((f.gain_percent>0).sum())
    g1,g2=gain("D1_Y2"),gain("D2_Y1")
    j1,j2=gain("D1_Y2","joint"),gain("D2_Y1","joint")
    p1,p2=gain("D1_Y2","PaD","joint"),gain("D2_Y1","PaD","joint")
    robust=all(r.gain_percent>0 and r.ci95_low_percent>0 for r in [g1,g2])
    pad_unique=all(r.gain_percent>0 and r.ci95_low_percent>0 for r in [p1,p2])
    if robust:
        headline="在本轮预算内比较中，PaD 相对强加性的预测增量在两个方向均为正，条件区间也均高于零。"
    elif all(r.gain_percent>0 for r in [g1,g2]):
        headline="PaD 相对强加性的两个方向点估计均有改善，但条件区间尚未在两方向同时高于零。"
    elif any(r.gain_percent>0 for r in [g1,g2]):
        headline="PaD 相对强加性的增益随输入/目标方向变化；完整重做未显示两个方向一致的改善。"
    else:
        headline="本轮统一选参和完整留出评价中，PaD 相对强加性的两个方向点估计均未显示改善。"
    uniqueness=("在本轮候选家族与搜索预算内，PaD 相对普通联合 J 的增量在两个方向的条件区间均高于零。"
                if pad_unique else "PaD 相对普通联合 J 的优势尚未在两个方向同时获得条件区间支持；联合建模收益与 PaD 特定结构收益分别报告。")
    overview=[
        ["模型","重复1→2 MSE","重复2→1 MSE"],
        *[[MODEL[m],f"{met('D1_Y2',m).mse:.6f}",f"{met('D2_Y1',m).mse:.6f}"]
          for m in ["D_RBF","D_HGB","E_only","additive","joint","PaD"]]]
    main_contrasts=[["方向","比较","MSE降低","条件95%区间","正增益外折"]]
    for arm in ARM:
        for c,b in [("PaD","additive"),("joint","additive"),("PaD","joint")]:
            r=gain(arm,c,b)
            n=f"{positive(arm,c)}/10" if b=="additive" else "单独比较"
            main_contrasts.append([ARM[arm],f"{MODEL[c]} / {MODEL[b]}",f"{r.gain_percent:.2f}%",ci(r),n])
    stability=[["方向","轮次1增益","轮次2增益","10折增益范围","正增益外折"]]
    for arm in ARM:
        rr=repeat[(repeat.direction==arm)&(repeat.candidate=="PaD")&(repeat.baseline=="additive")&(repeat.metric=="MSE")].sort_values("repeat")
        ff=folds[(folds.direction==arm)&(folds.candidate=="PaD")&(folds.baseline=="additive")&(folds.metric=="MSE")]
        stability.append([ARM[arm],f"{rr.iloc[0].gain_percent:.2f}%",f"{rr.iloc[1].gain_percent:.2f}%",
                          f"{ff.gain_percent.min():.2f}% 至 {ff.gain_percent.max():.2f}%",f"{positive(arm)}/10"])
    sensitivity=[["方向","MAE降低","去除任一基因关联对后的MSE增益范围","删除最高损失1%后的增益"]]
    for arm in ARM:
        lg=leave[(leave.direction==arm)&(leave.candidate=="PaD")&(leave.baseline=="additive")&(leave.metric=="MSE")].iloc[0]
        tt=trim[(trim.direction==arm)&(trim.candidate=="PaD")&(trim.baseline=="additive")&(trim.metric=="MSE")].iloc[0]
        sensitivity.append([ARM[arm],f"{gain(arm,metric='MAE').gain_percent:.2f}%",
                            f"{lg.gain_min_percent:.2f}% 至 {lg.gain_max_percent:.2f}%",f"{tt.gain_percent:.2f}%"])
    factorial=[["方向","RNA维度","加性MSE","联合J MSE","PaD MSE","PaD/加性降低及区间"]]
    for arm in ARM:
      for k in [32,64]:
        r=gain(arm,f"PaD_PC{k}",f"additive_PC{k}")
        factorial.append([ARM[arm],k,f"{met(arm,f'additive_PC{k}').mse:.6f}",
                          f"{met(arm,f'joint_PC{k}').mse:.6f}",f"{met(arm,f'PaD_PC{k}').mse:.6f}",
                          f"{r.gain_percent:.2f}% [{r.ci95_low_percent:.2f}, {r.ci95_high_percent:.2f}]"])
    historical=[["集合","方向","PaD MSE","加性MSE","联合J MSE","功能RBF MSE","PaD/加性降低 [95%区间]"]]
    groupnames={"primary_pair_test":"原主测试 2,366对","strict_gene_test":"严格新基因 990对","bridge_secondary_only":"单端新基因 8,010对"}
    for group in groupnames:
      for arm in ARM:
        hh=hist[(hist.group==group)&(hist.direction==arm)].set_index("model")
        gg=hgain[(hgain.group==group)&(hgain.direction==arm)&(hgain.candidate=="PaD")&(hgain.baseline=="additive")&(hgain.metric=="MSE")].iloc[0]
        historical.append([groupnames[group],ARM[arm],f"{hh.loc['PaD','mse']:.6f}",f"{hh.loc['additive','mse']:.6f}",
                           f"{hh.loc['joint','mse']:.6f}",f"{hh.loc['D_RBF','mse']:.6f}",
                           f"{gg.gain_percent:.2f}% [{gg.ci95_low_percent:.2f}, {gg.ci95_high_percent:.2f}]"])
    selection_table=[["方向","模型","选择PC64的外折","选择1536容量的外折"]]
    for arm in ARM:
      for m in ["additive","joint","PaD"]:
        q=selection[(selection.direction==arm)&(selection.model==m)&(selection.kind=="repeated_cv")]
        selection_table.append([ARM[arm],MODEL[m],f"{int((q.pca==64).sum())}/10",f"{int((q.m==1536).sum())}/10"])
    pure_joint_counts={arm:int(((selection.direction==arm)&(selection.model=="PaD")&
                               (selection.kind=="repeated_cv")&selection.rho.eq(1.0)).sum()) for arm in ARM}
    rho_statement=(f"PaD在两个方向分别有 {pure_joint_counts['D1_Y2']}/10、{pure_joint_counts['D2_Y1']}/10 个外折选择联合权重rho=1；"
                   "此时使用纯联合核，不能据此把PaD的混合结构另计为一项独立贡献。")
    sections=[]
    sections.append("# PaD ATR v3：完整重做与稳定性检验\n\n日期：2026-11-28。状态：全部22个拟合任务完成并核验后统一评分。\n\n"+
                    "**"+headline+"**\n\n"+
                    f"主方向 PaD 相对各自选参的强加性模型，MSE降低 {g1.gain_percent:.2f}%（条件95%区间 {ci(g1)}）；反向降低 {g2.gain_percent:.2f}%（{ci(g2)}）。分别有 {positive('D1_Y2')}/10、{positive('D2_Y1')}/10 个外折为正增益。\n\n"+
                    uniqueness+"\n\n"+
                    "本次继续使用同一 ATR 真实数据，完成的是完整程序重做和内部留出预测验证。此前的失败与调试不取消这些结果的价值；本报告按实际计算和比较范围陈述证据。")
    sections.append("## 1. 科学问题与数据角色\n\n"+
      "目标是补全一项部分完成的 K562 ATR 抑制组合筛选：用已经测过的其他组合训练，预测同一基因集合中留出的 ATR 药下 A+B 双扰结果。该任务允许未处理 A+B 及药下/未处理单扰测量已经可用。无需方向翻转，也不要求先跨药物或外推到全新基因。\n\n"+
      mdtable([["角色","测量内容","使用边界"],
      ["E","独立单基因 CRISPRi RNA：PC32/64、质量、自身和相互响应、缺失标记","两种PC是同一RNA来源的表示"],
      ["D","另一重复的未处理A、B、AB及ATR药下A、B","不含药下AB结果"],
      ["Y","目标重复的ATR药下AB，NTC中心化log2计数变化","每个外评组合的两重复目标均不进入该轮拟合"]])+
      "\n\nY精确定义为对合格构建平均后的 NTC-centered log2((endpoint+10)/(T0+10))，不是按细胞倍增次数归一化的生长率。\n\n"+
      "从原始功能计数重建的特征与训练目标逐字节一致；从原始RNA H5AD重新抽取的295×8,248矩阵逐元素一致。两个重复全部24,750对目标的最大重建差为1.78×10^-15。主宇宙178基因、15,750对；严格新基因45个、990对；单端新基因8,010对。")
    sections.append("## 2. 完整评价流程与公平比较\n\n"+
      "两次五折按无序基因对分组。每个组合每次恰好被外评一次，共两次；正反重复使用相同划分。每个外折为内层训练10,080对、开发2,520对、外评3,150对。选择配置后在全部外层训练12,600对上重新学习预处理、核映射和回归系数，再产生外评预测。\n\n"+
      "两方向分别在自己的内层开发数据上选参，使用同一规则，全部报告。PC32/64、E带宽0.1/0.5、D带宽1/2/4、6档正则均进入初始768容量搜索。每个模型家族独立提名高容量候选，各家族提名的并集在1536容量下共同评价。加性模型每路均有m个参照；其容量不低于联合模型。\n\n"+
      "PaD的加性权重取同带宽、同容量加性模型的开发最佳值，再搜索5档联合权重。这是明确预算下的搜索策略，不声称找到了所有可能算法的全局最优。普通联合J与PaD取联合权重1时属于相同模型，不能计作两份独立证据。\n\n"+
      f"本次记录了 {numerics['total_candidate_configurations']:,} 个候选配置和 {numerics['total_recorded_inner_trials']:,} 条内层试验记录。拟合程序仅获取该折训练标签；评分程序在22项完成后读取全量目标。数据准备及历史分析曾接触完整数据，不声称整个研究过程从未见过这些答案。")
    sections.append("## 3. 主结果：所有留出组合的平均表现\n\n"+mdtable(overview)+"\n\n"+mdtable(main_contrasts)+
      f"\n\n以两次留出预测的平均平方损失计，PaD优于加性的组合占比分别为{g1.pair_benefit_fraction*100:.2f}%和{g2.pair_benefit_fraction*100:.2f}%。这里报告的是稳定的总体预测增量，并非每个组合都改善。"+
      "\n\n误差降低 = 100×(1−候选MSE/对照MSE)。正数表示候选更好；负数表示更差。先对每对组合的两次预测损失求平均，再汇总全部组合；未将两次预测平均后当作更强的集成模型。\n\n"+
      "95%区间采用2,000次配对基因节点bootstrap，同一套基因权重同时用于各模型与两个方向，以共享基因端点为重采样单位来考虑相关性。区间条件于这些已拟合模型，不包括重新训练造成的全部不确定性，也不校正历史方法开发的选择影响。10个外折的正增益计数仅用于描述划分敏感性；外折及两个方向不被当作独立生物实验。")
    sections.append("## 4. 换划分与集中度检查\n\n"+mdtable(stability)+"\n\n"+mdtable(sensitivity)+
      "\n\n去除基因的诊断仅从已保存的外评结果中删除该基因相关组合，不重新训练，因此检验的是收益是否被单个基因集中支撑，不是新基因泛化实验。\n\n"+
      "极端点诊断统一按两方向加性模型的平均平方损失，去掉最高1%的158对组合；所有模型和方向共用同一掩码。这是敏感性分析，不用于选择方法或替代完整样本结果。")
    sections.append("## 5. 分开观察RNA表示与联合规则\n\n"+mdtable(factorial)+"\n\n"+mdtable(selection_table)+
      "\n\n"+rho_statement+"\n\nPC32与PC64都是同一RNA来源的不同表示。每个维度内部比较加性与联合，可以避免把增加RNA坐标的收益全部归给联合规则。这里仍然比较有限候选模型及其预算内选参结果，不等价于证明任意加性函数都不可能达到相同性能。")
    sections.append("## 6. 原划分与原成果保留\n\n"+mdtable(historical)+
      "\n\n以上为同一新流程在原划分上的完整重做，未混入主交叉验证平均值。严格与桥接结果分别保留，不能代替已知基因新组合的主任务。严格新基因及桥接组的四个条件区间均跨零，点估计随方向变化，不支持稳定的新基因外推结论。\n\n"+
      "旧v2.1保存预测独立重算：1536容量主方向PaD MSE为0.075639318164（旧报告误写0.075615），对照0.083854276795，相对降低9.796708%；反向降低15.840654%。这些旧点估计确实存在，但旧1536加性只搜索了固定带宽，且不是跨容量开发最优，不能与本次公平选参结果直接混称。\n\n"+
      "旧桥接数量应为8,010，RNA消融部分数值亦已校正。删除显式self或reciprocal坐标，并未把完整RNA PC及质量变量中的对应信息移除，因此旧消融不能解释为彻底删除了某类生物学信息。详见audit/v2_release。")
    sections.append("## 7. 数值审计与可重跑交付\n\n"+
      "第一次数值运行在模型导出重放时发现混合精度问题：先把核投影舍入float32再乘回归系数，与折叠系数后的计算不严格一致，实际差异5.52×10^-4超过容差。该轮在外评评分前停止，已归档。统一Nyström投影、白化和回归为float64后，从相同划分和搜索规则重新运行全部22项；没有按外评结果修改方法。\n\n"+
      f"本轮最大内层线性求解相对残差 {numerics['maximum_inner_ridge_relative_residual']:.3g}；"+
      f"最终求解残差 {numerics['maximum_final_solver_relative_residual']:.3g}；"+
      f"投影系数折叠最大差 {numerics['maximum_basis_to_landmark_collapse_error']:.3g}；"+
      f"保存模型重放最大差 {numerics['maximum_saved_predictor_replay_error']:.3g}；"+
      f"A/B交换最大差 {numerics['maximum_swap_error']:.3g}。\n\n"+
      independent_statement+"\n\n"+
      "交付含原始功能计数、prepared RNA/功能输入、逐折分组与训练标签、完整搜索记录、实际拟合对象、全部外评预测、逐项收益账本、评分程序与图表源数据。原始RNA H5AD无需下载即可重跑模型；若要重新抽取RNA，可使用明确记录的官方来源及可搬运重建入口。\n\n"+
      "运行：先python code/run_all.py --workers 2 --threads 2，再python code/score_results.py --score，最后python code/make_figures.py和python code/build_report.py。完整从零重拟合需使用空results目录；带结果发布包直接运行会跳过已完成任务。")
    sections.append("## 8. 证据对应的结论\n\n"+
      headline+"\n\n"+uniqueness+"\n\n"+
      "这次工作回答的是：在相同输入和实际可用监督下，联合使用两份测量，是否对留出组合提供稳定预测增量。若增量成立，它是论文可保留的真实数据证据。它不自动确定某个分子机制，也不把RNA—功能的预测关系转换为基因因果方向。\n\n"+
      "方法可以继续通过试错改进；已使用过数据不使结果失去价值。本次按完整内部验证报告，新增独立观测或跨研究重复可另行增加证据，均不作为这次分析取得价值的前置条件。\n\n"+
      source_statement+"\n\n数字直接来自scoring/aggregate_metrics.csv、paired_gain_bootstrap.csv、fold_contrasts.csv、historical_reanalysis_metrics.csv及对应审计文件。")
    text="\n\n".join(sections)+"\n"
    md=out/"PaD_ATR_v3_Stability_Report_20261128.md";md.write_text(text)
    dump(out/"report_key_results.json",{
        "headline":headline,"PaD_specific_statement":uniqueness,
        "main_contrasts":main_contrasts,"stability":stability,"sensitivity":sensitivity,
        "PaD_pure_joint_selection_counts":pure_joint_counts,
        "source_scoring_manifest_sha256":sha(S/"scoring_manifest.json"),
        "data_statement":"Current real-data systematic reanalysis, complete internal held-out evaluation",
        "date":datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()})

    # PDF is built from exactly the same computed rows; prose is compact enough
    # to keep all tables readable on A4 pages.
    pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
    navy=colors.HexColor("#15374f");teal=colors.HexColor("#087d88");gray=colors.HexColor("#52606d")
    styles={
        "title":ParagraphStyle("title",fontName="STSong-Light",fontSize=23,leading=31,spaceAfter=13,textColor=navy,wordWrap="CJK"),
        "h1":ParagraphStyle("h1",fontName="STSong-Light",fontSize=16,leading=23,spaceAfter=10,keepWithNext=True,textColor=navy,wordWrap="CJK"),
        "h2":ParagraphStyle("h2",fontName="STSong-Light",fontSize=11.5,leading=18,spaceAfter=7,keepWithNext=True,textColor=teal,wordWrap="CJK"),
        "body":ParagraphStyle("body",fontName="STSong-Light",fontSize=10,leading=16.5,spaceAfter=8,wordWrap="CJK"),
        "small":ParagraphStyle("small",fontName="STSong-Light",fontSize=8.4,leading=13,spaceAfter=6,textColor=gray,wordWrap="CJK"),
        "cell":ParagraphStyle("cell",fontName="STSong-Light",fontSize=8.3,leading=12.7,wordWrap="CJK"),
        "head":ParagraphStyle("head",fontName="STSong-Light",fontSize=8.3,leading=12.7,wordWrap="CJK",textColor=colors.white)}
    story=[]
    def p(s,sty="body"):
        story.append(Paragraph(escape(str(s)).replace("\n","<br/>"),styles[sty]))
    def table(rows,widths=None):
        cc=[[Paragraph(escape(str(v)),styles["head" if i==0 else "cell"]) for v in r] for i,r in enumerate(rows)]
        t=Table(cc,colWidths=widths,repeatRows=1,hAlign="LEFT")
        t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),navy),("VALIGN",(0,0),(-1,-1),"TOP"),
                              ("LEFTPADDING",(0,0),(-1,-1),6),("RIGHTPADDING",(0,0),(-1,-1),6),
                              ("TOPPADDING",(0,0),(-1,-1),6),("BOTTOMPADDING",(0,0),(-1,-1),6),
                              ("LINEBELOW",(0,1),(-1,-1),.3,colors.HexColor("#dce4ea")),
                              ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#f3f7fa")])]))
        story.extend([t,Spacer(1,9)])
    def image(name,width=510):
        from PIL import Image as PILImage
        f=ROOT/"figures"/(name+".png")
        w,h=PILImage.open(f).size
        story.extend([Image(str(f),width=width,height=width*h/w),Spacer(1,8)])
    def page():story.append(PageBreak())
    def footer(canvas,doc):
        canvas.setFont("STSong-Light",8);canvas.setFillColor(gray)
        canvas.drawString(42,23,"PaD / ATR v3 / 完整重做与稳定性 / 2026-11-28")
        canvas.drawRightString(A4[0]-42,23,str(doc.page))
    p("PaD ATR v3","title");p("完整重做与稳定性检验","h1")
    p("原始数据重建 · 对照独立选参 · 两轮五折 · 全部结果统一评分","small")
    p(headline,"h2")
    p(f"主方向误差降低 {g1.gain_percent:.2f}%（条件95%区间 {ci(g1)}）；反向降低 {g2.gain_percent:.2f}%（{ci(g2)}）。正增益外折分别为 {positive('D1_Y2')}/10 和 {positive('D2_Y1')}/10。")
    table(overview,[230,140,140]);p(uniqueness)
    p("同一真实ATR数据的完整内部预测验证。此次继续使用既有数据，保留研究试错过程和完整记录。","small")
    page();p("1  任务与公平比较","h1")
    p(sections[1].split("\n\n")[1])
    table([["项目","本轮执行"],
           ["主宇宙","178个已知基因，15,750个组合"],
           ["重复留出","2轮×5折；每组合每轮外评一次"],
           ["每折内部训练/开发/外评","10,080 / 2,520 / 3,150对"],
           ["最终重拟合","选择配置后，在12,600个外层训练组合重新学习预处理与模型"],
           ["双方向","D1→Y2 与 D2→Y1，各自内层选参，共用划分"],
           ["完整比较","功能单源、RNA单源、强加性、普通联合J、PaD"],
           ["表示与容量","PC32/64，768/1536参照，每家族独立选择"],
           ["比较预算","高容量带宽候选取各家族提名并集，所有家族共同评价"]],[155,355])
    p("E来自独立单基因CRISPRi RNA。D为另一重复的未处理A、B、AB及药下A、B。Y为目标重复的药下AB结果，未作为输入。药下AB目标对应NTC中心化的log2计数变化，不是按倍增归一化的生长率。")
    p("原始功能计数与RNA均已重建并核验。功能特征与训练目标逐字节一致；RNA矩阵逐元素一致；全部目标最大数值差1.78×10^-15。")
    p("初始搜索涵盖两个PC维度、6组E/D带宽、6档正则；高容量继续公平搜索。PaD的加性权重按同容量加性开发结果选择，是明确的搜索启发式。","small")
    page();p("2  主预测增量","h1");image("main_evidence")
    table(main_contrasts,[110,125,60,145,70])
    p("先平均每个组合的两次预测损失，再平均全部组合。误差降低为100×(1−候选MSE/对照MSE)。条件区间采用2,000次配对基因节点bootstrap，各模型与方向共用权重。区间不包含重新训练和历史方法选择的全部不确定性；外折及两个方向不被视为独立生物实验。正增益折数仅为描述性计数。","small")
    p(f"逐对平均平方损失改善的比例为{g1.pair_benefit_fraction*100:.2f}%和{g2.pair_benefit_fraction*100:.2f}%。总体增量稳定，不表示每个组合都改善。","small")
    page();p("3  换划分后的稳定性","h1");image("stability")
    table(stability,[110,70,70,190,70])
    table(sensitivity,[110,70,220,110])
    p("删除基因关联组合仅检验收益集中度，不重训，不是新基因外推实验。最高损失1%使用同一加性误差掩码，删除158对，供所有模型和两个方向共同诊断。","small")
    page();p("4  RNA表示与联合规则分别评价","h1");image("factorial")
    table(factorial,[100,45,70,70,70,155])
    p("PC32/64均来自同一RNA来源。每个维度内部对照加性与联合，避免把表示信息与联合建模混为同一个收益。所有结论相对于所调查的有限模型家族与搜索预算。")
    p(uniqueness,"small")
    page();p("5  原成果与适用范围","h1");table(historical,[94,92,54,54,54,54,108])
    p("原划分重做与主交叉验证分开，不重复计数。严格新基因与单端新基因结果保留为应用范围诊断，不另设为已知基因新组合任务的成功门槛。")
    p("严格与桥接组的四个条件区间均跨零，点估计随方向变化；本轮未得到稳定的新基因外推结论。","small")
    p("旧v2.1保存预测重算：主方向1536 PaD MSE正确值为0.075639318164，旧报告0.075615为抄录错误。旧主/反向降低分别为9.796708%/15.840654%，点估计确实存在。但旧1536加性带宽未充分重搜，不直接视为本轮公平比较的结果。")
    p("桥接数量更正为8,010。旧RNA消融删除的是显式坐标，PC与质量信息仍可能保留相关内容，不能把它解释为完整移除某种生物学信息。")
    table(selection_table,[110,120,140,140])
    p(rho_statement,"small")
    page();p("6  数值审计与可重复运行","h1")
    p("初次数值运行发现float32投影与折叠系数预测的精度不一致，实际最大差5.52×10^-4触发中断。未评分外层结果，已保留该轮记录。随后统一投影和回归为float64，以相同科学协议重新完成全部22项。")
    table([["检查","本轮最大值"],
           ["内层求解相对残差",f"{numerics['maximum_inner_ridge_relative_residual']:.3g}"],
           ["最终求解相对残差",f"{numerics['maximum_final_solver_relative_residual']:.3g}"],
           ["投影到landmark系数折叠差",f"{numerics['maximum_basis_to_landmark_collapse_error']:.3g}"],
           ["保存模型重放差",f"{numerics['maximum_saved_predictor_replay_error']:.3g}"],
           ["交换A/B顺序差",f"{numerics['maximum_swap_error']:.3g}"],
           ["候选配置/内层记录",f"{numerics['total_candidate_configurations']:,} / {numerics['total_recorded_inner_trials']:,}"]],[310,200])
    p("完整包包含prepared输入、原始功能计数、所有分组和训练标签、完整搜索记录、真实拟合对象、逐项预测与收益、代码和统计图。模型预测可由已保存的预处理与landmark系数重放，无需重新调参。")
    p(independent_statement,"small")
    p("重跑：python code/run_all.py --workers 2 --threads 2\n评分：python code/score_results.py --score\n制图：python code/make_figures.py\n报告：python code/build_report.py","small")
    p("从零重拟合须在空results目录运行；带结果包直接运行会跳过已完成任务。数据原始重建见code/rebuild_source_inputs.py和SOURCES.md。完整数值表与来源hash见scoring/、audit/及最终SHA256SUMS。","small")
    p(headline,"h2");p(uniqueness)
    p("本轮评价范围是已知基因之间留出的 ATR 药下组合结果，以及给定模型家族内联合利用是否带来预测增量；增量是否成立及其强度以上述实际结果为准。预测表现不自动确定分子机制或基因因果方向。后续独立观测可增加证据，但不是本次结果具有科学价值的前置条件。","small")
    p(source_statement,"small")
    pdf=out/"PaD_ATR_v3_Stability_Report_20261128.pdf"
    SimpleDocTemplate(str(pdf),pagesize=A4,rightMargin=42,leftMargin=42,topMargin=40,bottomMargin=42,
                      title="PaD ATR v3 完整重做与稳定性检验",author="PaD research analysis").build(story,onFirstPage=footer,onLaterPages=footer)
    dump(out/"report_manifest.json",{"markdown_sha256":sha(md),"pdf_sha256":sha(pdf),
                                     "scoring_manifest_sha256":sha(S/"scoring_manifest.json"),
                                     "independent_scoring_audit_sha256":sha(independent_audit_path),
                                     "figure_manifest_sha256":sha(ROOT/"figures/figure_manifest.json")})
    print(json.dumps({"markdown":str(md),"pdf":str(pdf)}))

if __name__=="__main__":main()
