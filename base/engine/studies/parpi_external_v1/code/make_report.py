#!/usr/bin/env python3
"""Render the completed PARPi experiment; never fit or alter scientific results."""
from __future__ import annotations
import argparse
import base64
import csv
import hashlib
import html
import json
import zipfile
from pathlib import Path


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument('--verification', type=Path)
    ap.add_argument('--zip', type=Path)
    args = ap.parse_args()
    root = args.root.resolve()
    scores = root / 'results/frozen_scores'
    complete = json.loads((scores / 'scoring_completion.json').read_text())
    assert complete['status'] == 'PASS' and complete['run_mode'] == 'full_gate_scoring'
    for name, digest in complete['outputs_sha256'].items():
        assert sha(scores / name) == digest, name
    def rows(name):
        with (scores / name).open(newline='') as f:
            return list(csv.DictReader(f))
    means = rows('metrics_mean_directions.csv')
    directions = rows('metrics_by_direction.csv')
    contrasts = rows('paired_bootstrap_contrasts.csv')
    def get(data, **query):
        found = [r for r in data if all(r[k] == str(v) for k, v in query.items())]
        assert len(found) == 1, query
        return found[0]
    def mse(year, model, group='primary_pair_test', cohort='full_RNA100'):
        return float(get(means, batch=year, model=model, group=group, cohort=cohort)['mse'])
    def contrast(year, model, group='primary_pair_test', cohort='full_RNA100', direction='mean_two_directions'):
        return get(contrasts, batch=year, comparator=model, group=group, cohort=cohort, direction=direction)
    def pct(r):
        return f"{float(r['relative_mse_improvement_pct']):+.3f}% [{float(r['relative_ci95_low_pct']):+.3f}%, {float(r['relative_ci95_high_pct']):+.3f}%]"
    md, body = [], []
    esc = html.escape
    def h(level, title):
        md.append('#' * level + ' ' + title + '\n')
        body.append(f'<h{level}>{esc(title)}</h{level}>')
    def p(text, emphasis=False):
        md.append(('**' + text + '**' if emphasis else text) + '\n')
        body.append(f'<p class="{"callout" if emphasis else "prose"}">{esc(text)}</p>')
    def li(items):
        md.append('\n'.join('- ' + item for item in items) + '\n')
        body.append('<ul>' + ''.join('<li>' + esc(item) + '</li>' for item in items) + '</ul>')
    def table(headers, data, caption=''):
        if caption:
            p(caption)
        data = [[str(c) for c in row] for row in data]
        md.append('| ' + ' | '.join(headers) + ' |\n| ' + ' | '.join('---' for _ in headers) + ' |\n' +
                  '\n'.join('| ' + ' | '.join(c.replace('|', '\\|') for c in row) + ' |' for row in data) + '\n')
        body.append('<div class="table-wrap"><table><thead><tr>' + ''.join('<th>' + esc(v) + '</th>' for v in headers) +
                    '</tr></thead><tbody>' + ''.join('<tr>' + ''.join('<td>' + esc(v) + '</td>' for v in row) + '</tr>' for row in data) + '</tbody></table></div>')
    def code(text):
        md.append('```bash\n' + text + '\n```\n')
        body.append('<pre><code>' + esc(text) + '</code></pre>')
    def fig(name, caption):
        md.append('![' + caption + '](report/figures/' + name + ')\n')
        body.append('<figure><img src="figures/' + name + '" alt="' + esc(caption, quote=True) + '"><figcaption>' + esc(caption) + '</figcaption></figure>')

    h(1, 'PaD：PARPi 独立真实数据与已发表外部基线')
    p('完成日期：2026-11-28（北京时间）｜研究版本：parpi_external_v1｜2023 主批次 + 2022 次批次')
    p('已经完成真实公开筛选数据上的模型拟合、预测封存、测试解封和正式评分。主测试中，PaD 未超过开发集预先选定的 K-EMF-b；PaD 与普通联合核 J 基本持平。结果应收紧论文的预测优势主张。', True)
    p('本报告记录的是公开实测 CRISPRi 数据的计算复验。PARPi 是独立数据来源，EMF 和 NG-MC 是正式发表的外部方法。它不声称新增湿实验，也不把自行设计的强加性内核或 HGB 包装成外部论文方法。')

    h(2, '1. 已完成什么，主要发现是什么')
    li([
        '两批原始 PARPi count 矩阵均已实际处理；采用完整单扰动 RNA 资源和预定 RNA≥100 队列，未按测试结果缩减到旧 ATR 重叠基因。',
        '两个已发表方法体系、三个具体模型：EMF-b、K-EMF-b、NG-MC；各比较原始终点和自然运输残差，共六个外部分支。每批、每方向各自只用开发集选参。',
        '四个内核／控制任务和四个外部任务均完成，最终保留 14 个模型条目（包含 best_external 别名）、两批、双方向及三组测试的 1,714,188 行冻结预测。',
        '2023 主测试：PaD 的 MSE 比预选 K-EMF-b 高 6.643%，95% 条件基因节点区间支持外部方法更好。2022 次批高 5.511%，区间跨零。',
        'PaD 对强加性内核和 D-only HGB 有主测试改善；相对普通联合核 J 几乎没有改善，当前证据不支持独特的 PaD 混合结构增益。',
        '独立实现重新核验 2,928 项数值比较，包括两批完整主测试的 2,000 次 bootstrap；主要误差、改善率和对应区间全部精确一致。'
    ])
    table(['批次', 'PaD MSE', '预选 K-EMF-b MSE', 'PaD 相对改善及 95% 条件区间'],
          [[y, f'{mse(y,"PaD"):.9f}', f'{mse(y,"best_external"):.9f}', pct(contrast(y,'best_external'))] for y in ['2023','2022']])
    p('相对改善 = 100 ×（比较器 MSE − PaD MSE）/ 比较器 MSE。正值表示 PaD 更好；负值表示 PaD 更差。2023 是预定主分析，2022 为次批分析，不把两批当作可交换的独立实验后合并显著性。')

    h(2, '2. 外部基线的同类性与发表状态')
    table(['对象', '正式出处／身份', '与当前任务的关系', '本轮状态'], [
        ['EMF-b、K-EMF-b', 'Bioinformatics 2020；10.1093/bioinformatics/btaa818', '连续型遗传互作矩阵补全；K-EMF 可使用基因侧信息', '已运行两种终点形式；同一篇方法论文的两个变体'],
        ['NG-MC', 'J. Computational Biology 2015；10.1089/cmb.2014.0158', '网络引导的连续 E-MAP 值补全', '已运行两种形式；保留公开 Python 3 core'],
        ['Dango', 'Cell Systems 2026；10.1016/j.cels.2026.101593', '原论文针对酵母三基因等高阶 GI；任务接近高阶章节', '已核实正式发表；未冒充本轮已完成的比较'],
        ['PARPi / GSE284018', '独立 K562 PARP inhibitor 筛选；核实到的数据论文仍为 bioRxiv 预印本', '真实测量数据资源，不是预测算法', '两批原始 count 已实际计算']
    ])
    p('选择 EMF／NG-MC 的理由是它们直接处理连续型基因互作矩阵和缺失组合，并有公开实现及明确的侧信息接口。其原始论文任务与本次药物双扰动终点并不完全相同；这里是明确声明的任务适配，不能称为复现原论文酵母排行榜，也不能由发表年份推导通用 SOTA。竞争力由本轮冻结主测试验证。')
    p('EMF 固定源 commit f7a144812a2446a09b08a6a4b3abf624205b28e0（MIT）；NG-MC 原方法仓库固定 commit 0ac02cdac02ee66a763f67d66159cbcba0254dab（GPL-3.0）。实际使用的 NG-MC Python 3 core 来自上述锁定 EMF 仓库的公开移植。原文件、许可证、Git blob 校验及适配差异均保留。EMF 为保持目标函数的 NumPy/SciPy CPU 实现；不声称与旧 TensorFlow 1 具有相同非凸优化轨迹。')

    h(2, '3. 队列、信息边界与目标定义')
    p('每批原始库包含 1,301,881 个 ordered guide-pair 构建，涉及 543 个目标基因。HGNC 映射得到 542 个唯一目标；503 个有单扰动 RNA，374 个满足 filtered cells≥100。保留完整 8,248 个 RNA 表达列。STRA13 的 previous symbol 不唯一，因此不进行有歧义的强行映射。RNA≥50 队列未在负结果出现后补做为替代主分析。')
    table(['输入 QC 后的数量', '2023 主批', '2022 次批'], [
        ['合格基因',366,371], ['训练 pairs',29183,30329], ['开发 pairs',6225,6478],
        ['主 pair 测试',6258,6486], ['strict 新基因测试',2631,2748],
        ['bridge 次要测试',21102,21996], ['全部合格 pairs',65399,68037]
    ])
    p('初始 374 个基因中预留 75 个 strict 基因；其余基因对按固定 SHA 顺序划分 train/development/primary。两批与两个方向共享原划分；T0 QC 后不重抽。一个 pair 的所有 guides、布局和两重复目标保持同组。主 pair 测试是训练基因的新组合；strict 两端基因均无目标训练标签，bridge 只有一端无目标训练标签。')
    p('构建两重复 T0 均≥50；pair 至少四个构建、每基因两条 guide、两种布局均出现。单 guide 至少八个 target/NTC 构建、四个不同 NTC、每布局至少两个。NTC 控制至少二十个构建、四个 guide。所有质控由输入和 T0 决定，目标值不参与排除；原作者 median35 规则只做描述。')
    p('构建端点为 log2((endpoint+10)/(T0+10))，再减对应重复／端点的 NTC/NTC 中位数。合法功能输入是输入重复的 DMSO 单扰动 A/B、药物单扰动 A/B 和 DMSO 双扰动 AB；预测目标是另一重复的药物双扰动 AB。该指标是 NTC 中心化 log2 计数变化，不是按群体倍增归一化的 γ／τ 生长表型，也不是进一步扣除预期后的 γGI／τGI 互作分数。同一 AB 的 DMSO 双扰动已经测得；这里的“未见组合”仅指其药物处理目标终点未进入训练。')
    p('D1→Y2 和 D2→Y1 分别拟合。每个任务使用目标重复在其他训练／开发 pair 上的标签；所有测试 pair 的两重复药物双扰动标签在全部预测封存前不解析。这是同批次部分监督的新组合预测，不能写成 ATR→PARP 或 2023→2022 的零样本迁移。')
    code('natural = DMSO_AB + (NIRAP_A - DMSO_A) + (NIRAP_B - DMSO_B)\nraw endpoint: fit Y\ntransport residual: fit (Y - natural), then add natural back')
    p('PCA、缺失值填充、标准化和相关带宽仅由当前训练基因／pair 拟合。K-EMF 的基因侧核与 NG-MC 的两张网络来自合法 RNA／质量及单扰动输入，不使用测试药物双扰动标签建网。全部候选参数、试验日志和信息边界检查随包提供。')

    h(2, '4. 完整主测试结果：全部 14 个固定条目')
    order = ['PaD','PaD_ATR_locked','ordinary_joint','strong_additive','D_HGB',
             'EMF_b_raw_endpoint','KEMF_b_raw_endpoint','NGMC_raw_endpoint',
             'EMF_b_natural_transport_residual','KEMF_b_natural_transport_residual',
             'NGMC_natural_transport_residual','best_external','calibrated_natural','natural']
    labels = {'PaD':'PaD（开发集选参）','PaD_ATR_locked':'PaD（固定 ATR 配置）',
              'ordinary_joint':'普通联合核 J','strong_additive':'强加性内核','D_HGB':'D-only HGB',
              'EMF_b_raw_endpoint':'EMF-b / raw endpoint','KEMF_b_raw_endpoint':'K-EMF-b / raw endpoint',
              'NGMC_raw_endpoint':'NG-MC / raw endpoint','EMF_b_natural_transport_residual':'EMF-b / residual',
              'KEMF_b_natural_transport_residual':'K-EMF-b / residual','NGMC_natural_transport_residual':'NG-MC / residual',
              'best_external':'best_external（预选 K-EMF-b raw 别名）','calibrated_natural':'校准自然运输','natural':'自然运输'}
    table(['模型', '2023：6,258 pairs', '2022：6,486 pairs'],
          [[labels[m],f'{mse("2023",m):.9f}',f'{mse("2022",m):.9f}'] for m in order],
          'MSE 越低越好。先计算每个 pair 的两个方向损失，再平均；不先平均预测与目标以抵消误差。')
    p('四个任务中，best_external 都由开发集选定为 K-EMF-b raw。测试表上 EMF-b raw 的 MSE 略低，但主比较器仍保留开发集预选值；没有用测试赢家替换比较器。raw/residual 两种形式全部报告，不按结果删去较差分支。')
    fig('primary_mse.png','图 1｜全部冻结条目的主 pair 测试 MSE；best_external 是已声明的别名。')
    table(['PaD 的比较对象', '2023 改善及 95% 条件区间', '2022 改善及 95% 条件区间'],
          [[labels[m],pct(contrast('2023',m)),pct(contrast('2022',m))]
           for m in ['best_external','ordinary_joint','strong_additive','D_HGB','PaD_ATR_locked']])
    fig('primary_contrasts.png','图 2｜PaD 的相对 MSE 改善；正值更好。区间条件于冻结模型，未作多重比较校正。')
    p('PaD 相对强加性内核的点估计改善超过 5%，但两批区间下界均低于 5%；因此只能称点估计达到预定 5% 工作阈值且改善方向获得条件区间支持，不能写成“有把握至少提高 5%”。PaD 与 J 的区间均跨零；这组结果不能支持额外混合参数带来的独立优势。PaD 对 HGB 的差异同时包含模型族差异，不能单独归因于 RNA 信息。')

    h(3, '4.1 双方向、主比较器与所选参数')
    mainmodels = ['PaD','ordinary_joint','strong_additive','D_HGB','best_external']
    dd=[]
    for y in ['2023','2022']:
        for d in ['D1_Y2','D2_Y1']:
            dd.append([y,d.replace('_','→')] + [f"{float(get(directions,batch=y,group='primary_pair_test',cohort='full_RNA100',direction=d,model=m)['mse']):.9f}" for m in mainmodels])
    table(['批次','方向','PaD','J','强加性','HGB','预选外部'], dd)
    selected=[]
    for y in ['2023','2022']:
        for d in ['D1_Y2','D2_Y1']:
            s=json.loads((root/f'results/kernel_{y}_{d}/selected.json').read_text())['PaD']
            selected.append([y,d,s['t'],s['rho'],s['alpha']])
    table(['批次','方向','t','rho','alpha'],selected)
    p('所有内核采用 PC64、每源 1,536 landmarks、wE=0.1、wD=1.0。2023 D1→Y2 的 PaD 选中 rho=1，逐点预测与普通 J 完全相同。ATR 固定对照始终为 t=0.5、rho=0.75、alpha=0.01；它只固定超参数，仍在本次 PARPi 训练数据上拟合。')
    p('MAE、Pearson 和 Spearman 均已按方向报告。四个主任务中，预选外部方法的这些点估计也均优于 PaD；高相关不等于学到独立 GI 机制。完整方向指标见 metrics_by_direction.csv。')

    h(2, '5. 次要分析：新基因与 ATR78 匹配子集')
    gg=[]
    for y in ['2023','2022']:
        for g,gl in [('strict_gene_test','strict'),('bridge_secondary_only','bridge')]:
            gg.append([y,gl]+[f'{mse(y,m,g):.9f}' for m in mainmodels])
    table(['批次','分组','PaD','J','强加性','HGB','预选外部'],gg)
    p('在两个 strict 组，K-EMF-b 的 MSE 达到约 0.54–0.57，而 PaD 约 0.031–0.034；这与当前潜变量适配对无目标标签新基因的冷启动限制相符，本轮未单独消融确定其原因。不能仅靠该对照宣称 PaD 对所有合法竞争方法都更强。D-only HGB 在 strict 组的 MSE 点估计反而最低。')
    table(['strict 组 PaD 对 HGB','相对改善及 95% 条件区间'],
          [[y,pct(contrast(y,'D_HGB','strict_gene_test'))] for y in ['2023','2022']])
    p('两个 strict 区间均跨零，且方向不支持 PaD 点估计优势。bridge 组 PaD、J 和 HGB 接近；没有用大幅落后的外部潜变量模型掩盖更强的合法内部对照。')
    matched=[]
    for y in ['2023','2022']:
        r=get(means,batch=y,group='primary_pair_test',cohort='matched_ATR78_secondary',model='PaD')
        matched.append([y,r['n_pairs'],f'{mse(y,"PaD",cohort="matched_ATR78_secondary"):.9f}',
                        f'{mse(y,"best_external",cohort="matched_ATR78_secondary"):.9f}',
                        pct(contrast(y,'best_external',cohort='matched_ATR78_secondary'))])
    table(['ATR78 次要主 pair 子集','pairs','PaD MSE','预选外部 MSE','相对改善及区间'],matched)
    p('ATR78 是旧 ATR 与完整 PARPi RNA≥100 的预定 78 基因交集，采用既有切分和已训练预测。两批结果方向不一致、区间宽，不能替代完整主队列。所有 matched/strict/bridge 指标同样保留在完整 CSV，不以是否有利决定呈现。')

    h(2, '6. 优化可靠性与测试访问审计')
    p('首次外部求解暴露部分 K-EMF 达到迭代上限。在目标尚未解封时保存数值修订 01：保留目标函数、原候选网格、seed 和信息边界，对全部 EMF／K-EMF 统一使用等价 Cholesky 白化并延长最多 5,000 步；NG-MC 原结果原样复用。旧结果作为历史保留，未按测试表现选择旧版或新版。')
    table(['数值记录','已观察状态'],[
        ['最终候选 trial', '256 个：192 个 EMF/K-EMF 重优化 + 64 个 NG-MC 原 trial'],
        ['候选数值可用', '200 个；其余 56 个达到迭代上限，全部状态保留，未用于最终候选选择'],
        ['最终六分支 × 四任务', '24 个最终模型全部满足预定可用性要求'],
        ['最终 EMF/K-EMF 的 16 个拟合', '均由目标变化 ftol 满足停止；没有一个达到白化 gtol=1e−7'],
        ['最终 NG-MC 的 8 个拟合', '保留原固定 300 步预算／停止规则；可用但不声称驻点收敛'],
        ['内核适配等价性', '与未改 v40 核心的小规模合法 train/dev fixture 最大预测差约 9.13e−12'],
        ['四个真实 kernel 任务的保存重播', '基底重播最大差约 3.61e−11；输入交换检查差为 0']
    ])
    p('ftol 代表最后目标变化足够小，不等于梯度为零；非凸矩阵分解也没有全局最优证书。优化边界以原 trial 与诊断完整披露，而不是把所有候选写成“充分收敛”。本次可确定的是，最终预选外部方法已具竞争力，并在主测试上优于 PaD。')
    table(['封存对象','SHA-256'],[
        ['原协议','33410b29e2e5734a9c628279ff56eddb352bba81f50d061819ac16f9fc743a05'],
        ['数值修订 01','1712abfd082674b934f450beb08431357160c12589cd84fa57223d51216722e7'],
        ['最终预测 seal','f48eeb83180b23ae1fc36aba8ebab80ea4071264d8d443ea88b607dd7e489c8e'],
        ['独立结果审计','1434f96b734fedb91d9db5f43b0869da98a39d2378e3692b7f68c58545692af3']
    ])
    p('最终 seal 绑定全部八个任务及 147 个直接证据文件；完成文件绑定的输出也重新逐项哈希。两批测试目标提取 gate 均通过后才运行正式 scorer。协议及修订是本地、测试访问前的时间与哈希记录，不冒称外部平台预注册。测试已经公开，本轮之后的模型改变应标为探索性，不能重新称为独立确认。')

    h(2, '7. 统计解释与独立数值复核')
    p('正式输出包括 336 行方向指标、168 行双方向均值、468 行预定对照。每个 batch/group/cohort 进行 2,000 次配对 gene-node bootstrap，seed=20261130。节点 multiplicity 的乘积成为该 pair 权重，所有模型及两方向共用权重。区间是未校正的 95% percentile 区间，条件于本次已拟合模型和观测队列；不覆盖模型选择、重新拟合、来源研究或跨实验室不确定性。')
    p('独立审计没有导入评分器函数：读取原 CSV 的 round-trip 浮点，按 row_id 显式 one-to-one join 并核验 pair/HGNC/group，以 NumPy 直接计算 MSE/MAE。另用独立节点 multiplicity 实现重做两批完整主测试全部 13 个比较器、两方向及均值的区间。')
    table(['独立核验项','最大绝对差'],[
        ['方向及平均 MSE/MAE','0'],['绝对与相对 MSE 改善','0'],['完整主测试独立 bootstrap 区间','0'],
        ['Pearson','1.6653e−15'],['Spearman','6.6613e−16'],['总计数值比较','2,928 项']
    ])
    p('均值终点使用每个 pair 的平均损失。若错误地先平均两方向预测与目标，PaD MSE 会降为约 0.01296／0.01055，造成误差抵消；正式结果为 0.02144／0.01805，独立核验确认没有这种错误。')

    h(2, '8. 无损交付与两种复现入口')
    p('本轮交付为新增实验增量，目录固定为 PaD/studies/parpi_external_v1/，可合入原代码包同名 PaD 目录。旧 v7 ZIP 已有 9,978,055 字节，因此新增包不冒称已经包含旧总包的全部内容。小于 10,000,000 字节的约束施加于本新增 ZIP；旧 v40/v7 的内容和校验值保持原版。')
    p('所有最终预测保持原 binary64。完全相同的列共享存储；v2 还利用已冻结低秩／仿射系数生成确定性压缩基准，将其与原预测的全部逐位差异可逆编码，再做字节重排与 XZ 压缩。基准中的函数近似只用于减小存储，所有差异都会被逐位补回。目标表共享行身份并保存原 binary64 数值和字符串例外。原 CSV 的列、行序、数字字符串和换行均可恢复，必须通过原 CSV SHA-256；不降精度、不舍入、不抽样、不删模型和测试行。')
    p('v2 编码器是在测试完成后的分发阶段新增的序列化工具，不拟合或选择科学模型；原 v1 编码器、科学代码、结果与 seal 均保持原哈希。完整公开 H5AD/count 大文件和完整可再生模型对象不另附于小型分发包；无损证据中仅保留恢复所需的少量已冻结系数。官方 URL、字节数、SHA、固定映射、依赖和完整重训 driver 保留。离线入口直接恢复最终预测并复算，完整重训则需要原始下载与计算时间。')
    h(3, '8.1 离线还原与重评分')
    code('cd PaD/studies/parpi_external_v1\npython -m pip install -r requirements.txt\npython verify_release.py --output /absolute/path/to/new_parpi_verification')
    p('入口要求新的空输出目录，恢复八份预测 CSV、两份测试目标 CSV 和历史审计记录，检查全部 19 个离线输入的哈希，再运行原评分器。默认要求四份科学结果 CSV 也逐字节一致。跨平台若仅末位不同，必须明确报告；只有显式 --allow-numeric-tolerance 才接受另行标注的数值容差状态。预测／目标原字节的要求不会放宽。')
    p('实际执行后的验收写入输出目录 release_verification.json。该验收是已发布证据的重评分，不是新拟合，也不重演第一次目标访问 gate，不产生另一份独立盲测证据。')
    h(3, '8.2 从官方原始数据完整重训')
    code('python code/prepare_refit.py \\\n  --source-dir /absolute/path/to/PaD/studies/parpi_external_v1 \\\n  --workdir /absolute/path/to/new_parpi_refit \\\n  --raw-dir /absolute/path/to/official_sources --download\n\npython code/refit_all.py --root /absolute/path/to/new_parpi_refit --dry-run\npython code/refit_all.py --root /absolute/path/to/new_parpi_refit')
    p('已经实际执行原始数据输入重建：503×8,248 RNA NPZ 与两批科学输入全部 SHA 完全一致，重建时解析的 held-out 药物双扰动数值字段为 0。便携重建使用包内封存的 HGNC／construct 映射和 gene_quality 元数据，表达数组、T0 与功能输入从官方原始文件重新计算。完整重训 driver 的预检已运行；为了验证分发包，没有再额外重复一遍完整模型搜索。首次真实拟合、保存系数重播、gate 和评分日志均保留。')
    p('精确运行环境记录为 Python 3.12.14、NumPy 2.3.5、SciPy 1.17.0、pandas 2.2.3、scikit-learn 1.8.0、h5py 3.16.0。运行 CPU 任务时固定线程和 seed；避免 python -O 关闭断言。来源数据可从 raw/ 两个 manifest 下载；固定 HGNC 小映射避免在线注释漂移。')
    table(['证据位置','内容'],[
        ['results/frozen_scores/（由 metadata.tar.xz 恢复）','四份完整指标／覆盖 CSV，评分输入 manifest、bootstrap 诊断、正式完成记录'],
        ['data/compact/','原预测和目标 CSV 的无损编码及逐文件哈希'],
        ['audits/independent_final_metrics.json','独立结果核验，含主比较和次要结果'],
        ['audits/portable_input_rebuild.json','原始数据到科学输入的字节一致性'],
        ['audits/external_convergence_summary.json','全部候选可用性和最终停止状态'],
        ['protocol/、predictions_frozen.json','原协议、数值修订、固定划分与最终预测封存'],
        ['docs/FULL_REFIT.md、README.md','完整重训、离线复算、失败处理和合并方法'],
        ['report/figures/','两幅原生 SVG 与 240 dpi PNG 科学图']
    ])

    h(2, '9. 对论文 v40 的具体含义与下一轮边界')
    li([
        '可以加入的新证据：在两个批次的独立 PARPi 真实数据上，完整 RNA≥100 队列的同批次监督新组合预测；明确报道外部方法优于 PaD 的主结果。',
        '可以保留的有限优势：相对强加性内核和 D-only HGB 的主 pair 测试改善；同时呈现与普通 J 几乎持平的结果。',
        '应收紧的表述：不要写普遍优于已发表同类方法、SOTA、独特 PaD 混合结构已获外部确认、或 ATR→PARPi 零样本迁移。',
        '新基因论证必须同时纳入 J/HGB 等合法强对照；不能以矩阵补全冷启动失效作为广泛优越性的主要证据。ATR78 子集不能覆盖主队列负结果。',
        '后续若继续改模型，先登记新的探索性假设，最终用另一个未访问的研究或新锁定外部评价验证；当前已解封测试不能再次称为新盲测。',
        'Dango 适合论文高阶扰动部分的下一轮外部对照，但需要公开、明确的任务适配与对应数据。它目前是已核实候选，不能写进已完成结果表。'
    ])
    p('可据此使用的结果表述：在预先划分的 PARPi 完整主队列上，PaD 相对强加性内核降低 MSE 约 5.8%／6.5%，但与普通联合核表现相近，其 MSE 仍高于开发集预选的 K-EMF-b。该研究支持对多源联合预测的有限收益进行进一步分析，尚不支持 PaD 对已发表方法具有普遍优势。', True)
    p('原 PARPi 论文链接的分析仓库在本次核实中无法获取，因此这里精确复现的是本报告明确规定的新终点分析，而不是原作者的 GI 零模型软件和原论文榜单。旧 ATR 结果此前已被接触，也没有重新包装成新的盲测。')

    h(2, '10. 原始文献与数据链接')
    sources=[
        ('EMF：Fan et al., Bioinformatics 2020', 'https://doi.org/10.1093/bioinformatics/btaa818'),
        ('EMF 官方代码', 'https://github.com/lrgr/EMF'),
        ('NG-MC：Zitnik and Zupan, J. Computational Biology 2015', 'https://doi.org/10.1089/cmb.2014.0158'),
        ('NG-MC 官方代码', 'https://github.com/mims-harvard/ngmc'),
        ('Dango：Cell Systems 2026，正式发表记录', 'https://pubmed.ncbi.nlm.nih.gov/42034054/'),
        ('PARPi 数据论文：Simpson et al., bioRxiv 2023', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC10462155/'),
        ('PARPi 官方 GEO 数据：GSE284018', 'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE284018'),
        ('Replogle et al., Cell 2022，单扰动 Perturb-seq', 'https://doi.org/10.1016/j.cell.2022.05.013'),
        ('完整 K562 H5AD 原文件', 'https://ndownloader.figshare.com/files/35773217')
    ]
    md.append('\n'.join(f'- [{label}]({url})' for label,url in sources)+'\n')
    body.append('<ul class="sources">'+''.join(f'<li><a href="{esc(url,quote=True)}">{esc(label)}</a></li>' for label,url in sources)+'</ul>')
    p('事实出处、许可证与适配差异另见 SOURCES.md；本报告的新数值来自包内冻结科学结果和独立审计，而非文献给出的旧 benchmark 值。')

    style='''*{box-sizing:border-box}html{font-size:16px}body{margin:0;background:#eef2f5;color:#192b39;font-family:Inter,"Noto Sans CJK SC","Microsoft YaHei",system-ui,sans-serif;line-height:1.85}main{max-width:1200px;margin:40px auto;background:#fff;padding:52px 60px;border-top:8px solid #187d9a;box-shadow:0 8px 40px #16364a12}h1{font-size:2.1rem;line-height:1.4;color:#102f43;margin:0 0 18px}h2{font-size:1.48rem;color:#123d51;border-bottom:2px solid #dfebef;padding:20px 0 10px;margin-top:36px}h3{font-size:1.12rem;margin-top:26px}p{margin:14px 0}p.callout{background:#eaf5f8;border-left:5px solid #187d9a;padding:18px 22px;font-weight:650}li{padding:3px 0}table{border-collapse:collapse;width:100%;font-size:.86rem;line-height:1.6;margin:10px 0 20px;font-variant-numeric:tabular-nums}th{background:#173e53;color:white;text-align:left;font-weight:600}td,th{border:1px solid #d4e1e7;padding:10px 12px;vertical-align:top}tr:nth-child(even){background:#f4f8fa}.table-wrap{overflow-x:auto}td{overflow-wrap:anywhere}figure{margin:24px 0}figure img{display:block;width:100%;height:auto;border:1px solid #e0e7eb}figcaption{font-size:.86rem;color:#526977;margin-top:10px}pre{padding:20px;background:#102b3d;color:#ebf3f8;border-radius:6px;overflow:auto;font-size:.83rem;line-height:1.7}code{font-family:ui-monospace,SFMono-Regular,Consolas,monospace}a{color:#0b698c}footer{border-top:1px solid #d4e1e7;margin-top:40px;padding-top:20px;color:#5a6b77;font-size:.8rem}.release{padding:18px 22px;background:#eff7ef;border:1px solid #bdd8bf}.sources{font-size:.9rem}@media(max-width:700px){main{margin:0;padding:25px 18px}h1{font-size:1.6rem}h2{font-size:1.3rem}table{font-size:.78rem}td,th{padding:8px}}@media print{body{background:white}main{max-width:none;box-shadow:none;margin:0;padding:15mm}h2,h3{break-after:avoid}figure,tr{break-inside:avoid}pre{white-space:pre-wrap}a{color:inherit}}'''
    def page(content):
        return '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>PaD PARPi 已发表外部基线与真实实验报告</title><style>'+style+'</style></head><body><main>'+content+'<footer>PaD · PARPi external baselines v1 · 2026-11-28<br>所有科学结果按原冻结协议保留；负结果、零结果及次要分析完整呈现。</footer></main></body></html>\n'
    core='\n'.join(body)
    reportdir=root/'report'; reportdir.mkdir(exist_ok=True)
    delivery=root/'deliverables';delivery.mkdir(exist_ok=True)
    if not args.verification:
        (root/'REPORT.md').write_text('\n'.join(md),encoding='utf-8')
        (reportdir/'PaD_PARPi_External_Report.html').write_text(page(core),encoding='utf-8')
        summary={'date':'2026-11-28','prediction_seal_sha256':complete['prediction_seal_sha256'],
                 'source_output_sha256':complete['outputs_sha256'],
                 'main_means':[r for r in means if r['cohort']=='full_RNA100' and r['group']=='primary_pair_test'],
                 'main_contrasts':[r for r in contrasts if r['cohort']=='full_RNA100' and r['group']=='primary_pair_test' and r['direction']=='mean_two_directions'],
                 'independent_audit_sha256':sha(root/'audits/independent_final_metrics.json')}
        (reportdir/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    if args.verification:
        assert args.zip and args.zip.is_file()
        v=json.loads(args.verification.read_text())
        assert v['status']=='PASS_BYTE_EXACT_RESCORING' and v['metric_byte_exact']
        assert args.zip.stat().st_size < 10_000_000
        with zipfile.ZipFile(args.zip) as archive:
            packaged_manifest = archive.read('PaD/studies/parpi_external_v1/capsule_manifest.json')
        verified_manifest = (Path(v['output'])/'capsule_manifest.json').read_bytes()
        assert hashlib.sha256(packaged_manifest).hexdigest() == hashlib.sha256(verified_manifest).hexdigest(), 'Verification is for a different release capsule'
        audit='<section class="release"><h2>交付前最终验收：通过</h2><p>已从最终 ZIP 新解压，在独立目录恢复全部 10 个原始 CSV，全部 19 个离线输入 SHA 精确匹配；重新计算的 4 份科学结果 CSV 逐字节一致。未重训模型，未重演首次测试访问。</p><p>压缩包：'+esc(args.zip.name)+'<br>大小：'+f'{args.zip.stat().st_size:,}'+' 字节（小于 10,000,000 字节）<br>SHA-256：'+sha(args.zip)+'</p><details><summary>展开完整验收 JSON</summary><pre>'+esc(json.dumps(v,ensure_ascii=False,indent=2))+'</pre></details></section>'
        core=core.replace('<h2>1. ',audit+'\n<h2>1. ',1)
    for name in ['primary_mse.png','primary_contrasts.png']:
        data=base64.b64encode((reportdir/'figures'/name).read_bytes()).decode()
        core=core.replace('src="figures/'+name+'"','src="data:image/png;base64,'+data+'"')
    outfile=delivery/'PaD_PARPi_External_Report.html'
    outfile.write_text(page(core),encoding='utf-8')
    print(json.dumps({'status':'PASS','standalone_html':str(outfile),'bytes':outfile.stat().st_size,'verification_included':bool(args.verification)},ensure_ascii=False))


if __name__=='__main__':
    main()
