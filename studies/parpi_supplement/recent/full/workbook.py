"""Generate the Chinese decision ledger from verified scorer CSVs."""
import argparse
import json
from pathlib import Path
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

REF={'equal':'等权排序','single':'搭档单扰动','base':'原配对模型'}
METH={'listwise':'主模型 · 短名单排序','neighbor':'诊断 · 其他搭档残差','functional':'诊断 · 未用药表型','consensus':'诊断 · 一致性组合'}
METH.update({k+'_disagree':v+'（仅分歧）' for k,v in list(METH.items())})
COLOR={'head':'213B55','accent':'0F716A','pale':'E8F4F2','white':'FFFFFF','neg':'F9E6E3','muted':'506376'}


def draw(wb,title,caption,df,nformats=None):
    ws=wb.create_sheet(title)
    cols=len(df.columns)
    ws.merge_cells(start_row=1,start_column=1,end_row=1,end_column=max(1,cols))
    c=ws.cell(1,1,title)
    c.font=Font(name='Microsoft YaHei',size=15,bold=True,color=COLOR['white'])
    c.fill=PatternFill('solid',fgColor=COLOR['head'])
    ws.row_dimensions[1].height=30
    ws.merge_cells(start_row=2,start_column=1,end_row=2,end_column=max(1,cols))
    d=ws.cell(2,1,caption)
    d.font=Font(name='Microsoft YaHei',size=10,color=COLOR['muted'])
    d.alignment=Alignment(wrap_text=True,vertical='center')
    ws.row_dimensions[2].height=36
    for i,col in enumerate(df.columns,1):
        h=ws.cell(3,i,col)
        h.fill=PatternFill('solid',fgColor=COLOR['accent'])
        h.font=Font(name='Microsoft YaHei',color='FFFFFF',bold=True,size=10)
        h.alignment=Alignment(vertical='center',wrap_text=True)
        if col in ('条目','内容'):
            width=35 if col=='条目' else 110
        elif col in ('模型','评价','对象','锚点标识'):
            width=34
        else:
            width=max(12,min(27,2.0*len(col)+3))
        ws.column_dimensions[get_column_letter(i)].width=width
    ws.row_dimensions[3].height=32
    for j,values in enumerate(df.itertuples(index=False,name=None),4):
        for i,(col,val) in enumerate(zip(df.columns,values),1):
            if pd.isna(val):
                val=None
            elif hasattr(val,'item'):
                val=val.item()
            if isinstance(val,bool):
                val='是' if val else '否'
            cell=ws.cell(j,i,val)
            if nformats is not None and col in nformats:
                cell.number_format=nformats[col]
            elif any(t in col for t in ['ρ','百分点','下限','上限','比例']):
                cell.number_format='0.0000;[Red]-0.0000;0.0000'
            if isinstance(val,str) and val in ('修对','修回','损失','改错'):
                cell.fill=PatternFill('solid',fgColor=COLOR['pale'] if val in ('修对','修回') else COLOR['neg'])
    ws.auto_filter.ref=f'A3:{get_column_letter(cols)}{ws.max_row}'
    ws.freeze_panes='C4'
    ws.sheet_view.showGridLines=False
    ws.sheet_properties.pageSetUpPr.fitToPage=True
    return ws


def label(df):
    d=df.copy()
    if 'method' in d:d['method']=d.method.map(lambda v:METH.get(v,v))
    if 'reference' in d:d['reference']=d.reference.map(REF)
    if 'task' in d:
        d.task=d.task.replace({'2022_R0':'2022→2023','2023_R0':'2023→2022','all_slots':'合计','equal_task_mean':'各方向等权均值'})
    return d


def cols(df,mapping):
    return label(df)[list(mapping)].rename(columns=mapping)


def build(scores,out):
    get=lambda file:pd.read_csv(scores/file,float_precision='round_trip')
    log=get('all_scored_slots.csv.gz')
    summary=get('paired_summary.csv')
    sens=get('anchor_sensitivity.csv')
    opp=get('within_188_summary.csv')
    receipt=json.loads((scores/'score_receipt.json').read_text())
    wb=Workbook();wb.remove(wb.active)
    guide=[
        ('问题','在完整 JIPM 与搭档单扰动各自前三名的并集中，每个锚点只能选一个搭档。'),
        ('主要方法','主模型为训练侧学习的短名单排序。部署时仅在原等权与原配对分歧时换选。另列解除约束的结果；每种评分器对应两种部署方式。'),
        ('跨年主终点','同一锚点的原始全候选池内，目标年两次重复的 ρ 均小于零、名次均在前 ceil(池大小/10)。ρ 越负，额外增敏越强。'),
        ('两个方向','2022→2023 和 2023→2022 各 291 个锚点。同一研究两个批次。跨年比较有两个主参照，原等权与搭档单扰动。'),
        ('同年主终点','从单一输入重复预测相反重复的负 ρ 实测第一名，共 1,174 个名额。原配对模型命中 908。'),
        ('机会分母','188 个名额是原配对模型漏掉、短名单仍含实测第一的全部机会。其中 153 个也被原等权漏掉。'),
        ('改判账本','跨年换选按每个参照逐行列出。实测 ρ 及其差均来自目标年，差值为新减旧；换了搭档但强命中状态相同的记作持平。'),
        ('重加权','10,000 次锚点指数重加权；相同权重同时用于两个年份方向。所列为净命中率差的中央 95% 范围，单位为百分点。'),
        ('完整性','文件包含主模型和全部诊断的记账。复现包内的逐名额、逐短名单 CSV 保留全部标识、得失和重复读数。'),
        ('评分记录',f"每种方法 {receipt['slots_per_method']['cross']} 个跨年、{receipt['slots_per_method']['within']} 个同年名额。全池候选记录 {receipt['pool_rows']:,} 条，短名单内 {receipt['shortlist_rows']:,} 条。")
    ]
    draw(wb,'阅读说明','本工作簿记录封存提名在同一候选池、同一实验预算下的比较。',pd.DataFrame(guide,columns=['条目','内容']))
    cross=summary[(summary.scope=='cross')&(summary.task!='all_slots')].merge(
        sens[(sens.scope=='cross')&(sens.metric=='hit')][['method','task','reference','low','high']],on=['method','task','reference'],validate='one_to_one')
    draw(wb,'跨年双重复','每个方向单列；净新增等于修对数减去损失数。',cols(cross,{'method':'模型','task':'来源→目标','reference':'参照','n':'名额','changed':'换选','hit_selected':'新强命中','hit_reference':'原强命中','hit_gains':'修对','hit_losses':'损失','hit_net':'净新增','hit_net_pp':'净增百分点','low':'范围下限','high':'范围上限','mean_delta_rho':'平均Δρ'}))
    w=opp.merge(summary[(summary.scope=='within')&(summary.reference=='base')][['method','task','hit_selected','hit_reference','hit_net']],on=['method','task'],validate='one_to_one')
    draw(wb,'同年第一名','原配对正确 − 从原正确中损失 ＋ 从188中修回 = 新命中实测第一。153 属于 188 的子集。',cols(w,{'method':'模型','task':'输入年与重复','n':'名额','base_exact':'原命中第一','selected_exact':'新命中第一','opportunity_188':'可修机会','repaired_188':'其中修回','opportunity_153':'共同漏机会','repaired_153':'共同漏修回','original_908_retained':'原正确保住','original_908_lost':'原正确损失','hit_selected':'新同年强命中','hit_reference':'原同年强命中','hit_net':'强命中净增'}))
    long=[]
    for ref in REF:
        part=log[(log.scope=='cross')&log['changed_vs_'+ref]].copy()
        part['reference']=ref
        for name in ('partner','rho1','rho2','rank1','rank2','hit'):
            part['previous_'+name]=part[ref+'_'+name]
        part['d1']=part['rho1_delta_vs_'+ref];part['d2']=part['rho2_delta_vs_'+ref]
        part['outcome']=part['hit_delta_vs_'+ref].map({-1:'改错',1:'修对',0:'持平'})
        long.append(part)
    crosschanges=pd.concat(long,ignore_index=True)
    crosschanges['ord']=crosschanges.method.ne('listwise_disagree').astype(int)
    crosschanges=crosschanges.sort_values(['ord','method','source_year','reference','outcome','anchor'])
    draw(wb,'跨年换选账本','每个变更按参照列出；可筛选「修对」「改错」或查阅指定锚点。两次重复均从原始全池排名。',cols(crosschanges,{'method':'模型','source_year':'来源年','target_year':'目标年','reference':'参照','outcome':'强命中变化','anchor':'锚点','previous_partner':'原搭档','selected_partner':'新搭档','previous_rho1':'原ρ1','selected_rho1':'新ρ1','d1':'Δρ1','previous_rho2':'原ρ2','selected_rho2':'新ρ2','d2':'Δρ2','previous_rank1':'原名次1','previous_rank2':'原名次2','selected_rank1':'新名次1','selected_rank2':'新名次2','pool_size':'全池大小'}))
    detail={'method':'模型','source_year':'年份','input_rep':'输入重复','anchor':'锚点','base_partner':'原配对提名','equal_partner':'原等权提名','selected_partner':'新提名','shortlist_best_partner':'短名单内实测最优','original_153':'双方原来皆漏','selected_exact':'新命中第一','base_scoring_rho':'原配对实测ρ','selected_scoring_rho':'新实测ρ','scoring_rho_delta_vs_base':'Δρ','selected_rank1':'新名次1','selected_rank2':'新名次2','pool_size':'全池大小'}
    for title,flag,note in [('同年188个机会','original_188','每种评分器与部署方式均列足188行；筛选「双方原来皆漏」可查对应的153行。'),('原908中损失','loss_from_908','从原配对模型的908个实测第一名命中中丢掉的全部名额。')]:
        sub=log[log[flag]].sort_values(['method','source_year','input_rep','anchor'])
        draw(wb,title,note,cols(sub,detail))
    frontier=get('shortlist_ceiling.csv')
    frontier['metric']=frontier.metric.replace({'hit':'强命中','exact':'实测第一'})
    draw(wb,'短名单可达上限','用目标实测值事后定位短名单是否含有正确搭档。这里的上限表示可供算法学习的空间。',cols(frontier,{'scope':'任务','task':'年份或重复','metric':'评价','n':'名额','equal':'原等权','single':'单扰动','base':'原配对','two_offer_cover':'原两提名任取','shortlist_ceiling':'短名单可达','whole_pool_ceiling':'全池可达'}))
    limits=get('constraint_ceiling_summary.csv')
    limits.search_space=limits.search_space.replace({'guarded_proposals':'四种受限提名的并集','eligible_shortlist':'遵守分歧限制的全部短名单','full_shortlist':'解除分歧限制的全部短名单'})
    draw(wb,'跨年可修上限','固定原等权已命中数，假设能从允许集合中选中每一个可用强命中，所得为事后上限。末列是全部有利、零损失时可达到的最小单侧符号检验 P。',cols(limits,{'source_year':'来源年','target_year':'目标年','search_space':'对象','n':'锚点','original_equal':'原等权命中','perfect_selection_hits':'理想命中上限','largest_possible_gain':'可净增上限','min_one_sided_exact_sign_p_if_zero_losses':'最小单侧P'}))
    out.parent.mkdir(parents=True,exist_ok=True);wb.save(out)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--scores',type=Path,required=True);a.add_argument('--out',type=Path,required=True)
    v=a.parse_args();build(v.scores,v.out)
