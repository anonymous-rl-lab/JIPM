#!/usr/bin/env python3
"""Create exportable ATR figures from complete, hash-verified scoring tables.

The script never fits or selects a model, recalculates scores, or substitutes
illustrative numbers. It requires scoring_manifest.json with status=complete
and verifies all three input-table hashes before opening the CSV contents.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import blended_transform_factory
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
SOURCE_TABLES=('aggregate_metrics.csv','paired_gain_bootstrap.csv','fold_contrasts.csv')
ARMS=('D1_Y2','D2_Y1')
ARM_LABELS={'D1_Y2':'D1 → Y2','D2_Y1':'D2 → Y1'}
COLORS={'PaD':'#008C82','joint':'#3572B0','additive':'#E28B39','D_RBF':'#7C858E'}
LABELS={'PaD':'PaD','joint':'Joint','additive':'Additive','D_RBF':'Function-only'}
FOLD_ORDER=[(r,f) for r in range(2) for f in range(5)]


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(4*1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def dump(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def style():
    plt.rcParams.update({
        'font.family':'DejaVu Sans','font.size':10,
        'axes.titlesize':12,'axes.titleweight':'semibold',
        'axes.labelsize':10,'axes.linewidth':.75,
        'axes.spines.top':False,'axes.spines.right':False,
        'xtick.labelsize':9,'ytick.labelsize':9,
        'legend.fontsize':9,'legend.frameon':False,
        'lines.linewidth':1.5,'lines.markersize':5.5,
        'figure.facecolor':'white','axes.facecolor':'white',
        'savefig.facecolor':'white','savefig.dpi':300,
        'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
        'axes.unicode_minus':True,
    })


def load_scores(score_dir):
    manifest_path=score_dir/'scoring_manifest.json'
    if not manifest_path.is_file():raise RuntimeError('Complete scoring manifest is required before plotting')
    manifest=json.loads(manifest_path.read_text())
    if manifest.get('status')!='complete':raise RuntimeError('Scoring is not complete')
    expected={item['path']:item['sha256'] for item in manifest['files']}
    hashes={}
    # Verify bytes before reading any table values.
    for name in SOURCE_TABLES:
        p=score_dir/name
        if name not in expected or not p.is_file():raise RuntimeError(f'Missing scored table: {name}')
        hashes[name]=sha(p)
        if hashes[name]!=expected[name]:raise RuntimeError(f'Scored table hash mismatch: {name}')
    tables={name:pd.read_csv(score_dir/name) for name in SOURCE_TABLES}
    metrics=tables['aggregate_metrics.csv'];contrasts=tables['paired_gain_bootstrap.csv'];folds=tables['fold_contrasts.csv']
    required={
        'aggregate_metrics.csv':['analysis','group','direction','model','mse','n_pairs','n_repeats'],
        'paired_gain_bootstrap.csv':['analysis','group','direction','metric','candidate','baseline','gain_percent','ci95_low_percent','ci95_high_percent'],
        'fold_contrasts.csv':['analysis','direction','metric','candidate','baseline','repeat','fold','gain_percent'],
    }
    for name,cols in required.items():
        missing=set(cols)-set(tables[name].columns)
        if missing:raise ValueError(f'{name} lacks columns: {sorted(missing)}')
    metrics=metrics[metrics.analysis.eq('repeated_grouped_cv')&metrics.group.eq('main')].copy()
    contrasts=contrasts[contrasts.analysis.eq('repeated_grouped_cv')&contrasts.group.eq('main')&contrasts.metric.eq('MSE')].copy()
    folds=folds[folds.analysis.eq('outer_fold')&folds.metric.eq('MSE')].copy()
    if set(metrics.direction)!=set(ARMS) or set(contrasts.direction)!=set(ARMS):
        raise ValueError('Exactly the two specified repeat directions are required')
    if not metrics.n_repeats.eq(2).all():raise ValueError('Main figures require two-repeat OOF summaries')
    if len(metrics.n_pairs.unique())!=1:raise ValueError('Model pair universes differ')
    return metrics,contrasts,folds,{'manifest_sha256':sha(manifest_path),'table_sha256':hashes,'n_pairs':int(metrics.n_pairs.iloc[0])}


def one(frame,description,**criteria):
    mask=np.ones(len(frame),dtype=bool)
    for col,value in criteria.items():mask &= frame[col].eq(value).to_numpy()
    result=frame.loc[mask]
    if len(result)!=1:raise ValueError(f'{description}: expected one row, found {len(result)}')
    return result.iloc[0]


def mean_mse(metrics,arm,model):
    row=one(metrics,'mean MSE',direction=arm,model=model)
    value=float(row.mse)
    if not np.isfinite(value) or value<0:raise ValueError('MSE must be finite and nonnegative')
    return value


def gain_row(contrasts,arm,candidate,baseline):
    row=one(contrasts,'paired contrast',direction=arm,candidate=candidate,baseline=baseline)
    point,lo,hi=map(float,[row.gain_percent,row.ci95_low_percent,row.ci95_high_percent])
    if not np.isfinite([point,lo,hi]).all() or lo>hi:raise ValueError('Invalid contrast or interval')
    return point,lo,hi


def padded_limits(values,include_zero=True,min_pad=.4,fraction=.11):
    values=np.asarray(values,dtype=float)
    if include_zero:values=np.r_[values,0.]
    if not np.isfinite(values).all():raise ValueError('Nonfinite plot values')
    low,high=float(values.min()),float(values.max())
    padding=max(min_pad,(high-low)*fraction)
    return low-padding,high+padding


def clean_axis(ax,axis='y'):
    ax.set_axisbelow(True)
    ax.grid(axis=axis,color='#E4E8EB',linewidth=.65)
    ax.tick_params(axis='both',length=3,color='#707780')


def hinterval(ax,y,point,lo,hi,color,marker='o'):
    # Percentile intervals need not contain the point estimate: draw limits
    # directly instead of imposing nonnegative xerr around the point.
    ax.hlines(y,lo,hi,color=color,linewidth=1.65,zorder=3)
    ax.vlines([lo,hi],y-.10,y+.10,color=color,linewidth=1.25,zorder=3)
    ax.plot(point,y,marker=marker,linestyle='none',color=color,markersize=5.8,zorder=4)


def vinterval(ax,x,point,lo,hi,color,marker='o'):
    ax.vlines(x,lo,hi,color=color,linewidth=1.65,zorder=3)
    ax.hlines([lo,hi],x-.045,x+.045,color=color,linewidth=1.25,zorder=3)
    ax.plot(x,point,marker=marker,linestyle='none',color=color,markersize=5.8,zorder=4)


def save_figure(fig,out,name,caption):
    files=[]
    for extension in ['png','svg','pdf']:
        path=out/f'{name}.{extension}'
        fig.savefig(path,dpi=300,bbox_inches='tight',pad_inches=.12)
        files.append(path)
    caption_path=out/f'{name}.caption.txt'
    caption_path.write_text(caption+'\n')
    files.append(caption_path)
    plt.close(fig)
    return files


def main_evidence(metrics,contrasts,out,n_pairs):
    fig,(ax1,ax2)=plt.subplots(1,2,figsize=(12.8,5.15),gridspec_kw={'width_ratios':[1.04,1.]},layout='constrained')
    models=['PaD','additive','joint','D_RBF'];width=.18;x=np.arange(2)
    data=[];maxval=0.
    for j,model in enumerate(models):
        vals=[mean_mse(metrics,arm,model) for arm in ARMS]
        maxval=max(maxval,max(vals))
        bars=ax1.bar(x+(j-1.5)*width,vals,width,color=COLORS[model],label=LABELS[model],zorder=3)
        ax1.bar_label(bars,labels=[f'{value:.4f}' for value in vals],padding=3,fontsize=8)
        data.extend({'panel':'mean_mse','direction':arm,'model':model,'mse':value} for arm,value in zip(ARMS,vals))
    ax1.set_xticks(x,[ARM_LABELS[arm] for arm in ARMS]);ax1.set_ylabel('Mean out-of-fold MSE')
    ax1.set_ylim(0,max(maxval*1.25,1e-6));ax1.set_title('A  Predictive error',loc='left')
    ax1.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,1.0),columnspacing=1.3,handlelength=1.3)
    clean_axis(ax1)
    comparisons=[('PaD','additive'),('joint','additive'),('PaD','joint')]
    ys=[6,5,4,2,1,0];limits=[];yticks=[];labels=[]
    for a,arm in enumerate(ARMS):
        for j,(candidate,baseline) in enumerate(comparisons):
            y=ys[a*3+j];point,lo,hi=gain_row(contrasts,arm,candidate,baseline)
            hinterval(ax2,y,point,lo,hi,COLORS[candidate],marker='o' if a==0 else 's')
            limits.extend([point,lo,hi]);yticks.append(y);labels.append(f'{LABELS[candidate]} vs {LABELS[baseline]}')
            if candidate=='PaD' and baseline=='joint':
                ax2.text(.015,y+.23,f'{point:.2f}%  [{lo:.2f}, {hi:.2f}]',
                         transform=blended_transform_factory(ax2.transAxes,ax2.transData),
                         fontsize=8,color='#404951',
                         bbox={'facecolor':'white','edgecolor':'none','pad':1.2})
            data.append({'panel':'relative_gain','direction':arm,'candidate':candidate,'baseline':baseline,
                         'gain_percent':point,'ci95_low_percent':lo,'ci95_high_percent':hi})
        ax2.text(.015,ys[a*3]+.62,ARM_LABELS[arm],transform=blended_transform_factory(ax2.transAxes,ax2.transData),
                 fontsize=9,fontweight='semibold',color='#404951')
    ax2.set_yticks(yticks,labels);ax2.set_ylim(-.65,7.15);ax2.set_xlim(*padded_limits(limits))
    ax2.axvline(0,color='#515A63',linestyle='--',linewidth=1.,zorder=1)
    ax2.axhline(3.15,color='#E1E5E8',linewidth=.7)
    ax2.set_xlabel('Relative MSE reduction (%)\nConditional 95% gene-node interval')
    ax2.set_title('B  Paired predictive increment',loc='left');clean_axis(ax2,axis='x')
    ax2.xaxis.set_major_locator(MaxNLocator(nbins=6))
    fig.suptitle('ATR combination prediction: joint and additive use of measurements',fontsize=13,fontweight='semibold')
    caption=(f'Main evidence. Mean out-of-fold squared losses for {n_pairs:,} known-gene combinations, evaluated in two repeated five-fold partitions. '
             'The two loss values for each pair are averaged before aggregating across pairs; predictions are not averaged before scoring. '
             'Left: PaD, source-additive, ordinary joint, and function-only RBF models selected within each family using inner-development data. '
             'Right: relative MSE reduction versus the named comparator; positive values favor the candidate and negative values favor the comparator. '
             'Intervals are paired gene-node bootstrap percentile intervals conditional on the current predictors and analysis pipeline. '
             'D1 → Y2 and D2 → Y1 reuse the same two biological repeats. '
             '\n中文：主证据图。左侧为两个重复方向的平均外层留出误差，右侧为配对增益及条件95%区间；负增益和跨零区间均如实保留。')
    return save_figure(fig,out,'main_evidence',caption),data


def stability(folds,out):
    fig,axes=plt.subplots(1,2,figsize=(12.8,4.7),sharey=True,layout='constrained')
    data=[];allvalues=[];series={}
    for arm in ARMS:
        for candidate in ['PaD','joint']:
            vals=[]
            for repeat,fold in FOLD_ORDER:
                row=one(folds,'outer-fold gain',direction=arm,candidate=candidate,baseline='additive',repeat=repeat,fold=fold)
                value=float(row.gain_percent)
                if not np.isfinite(value):raise ValueError('Nonfinite fold gain')
                vals.append(value);allvalues.append(value)
                data.append({'direction':arm,'repeat':repeat,'fold':fold,'candidate':candidate,'baseline':'additive','gain_percent':value})
            series[(arm,candidate)]=vals
    for index,(ax,arm) in enumerate(zip(axes,ARMS)):
        for candidate,marker in [('PaD','o'),('joint','s')]:
            ax.plot(np.arange(10),series[(arm,candidate)],marker=marker,color=COLORS[candidate],
                    label=f'{LABELS[candidate]} vs Additive',linewidth=1.25,markersize=5.3,zorder=3)
        ax.axhline(0,color='#515A63',linestyle='--',linewidth=1.)
        ax.axvline(4.5,color='#BAC3CB',linestyle=':',linewidth=.85)
        ax.set_xticks(np.arange(10),[f'r{r}f{f}' for r,f in FOLD_ORDER],rotation=40,ha='right')
        ax.set_xlim(-.4,9.4);ax.set_xlabel('Outer fold (two repeated partitions)')
        ax.set_title(f'{chr(65+index)}  {ARM_LABELS[arm]}',loc='left');ax.legend(loc='best')
        clean_axis(ax)
    axes[0].set_ylabel('Relative MSE reduction vs Additive (%)')
    axes[0].set_ylim(*padded_limits(allvalues,min_pad=.8))
    fig.suptitle('Stability across the ten outer folds',fontsize=13,fontweight='semibold')
    caption=('Outer-fold stability. Each panel shows all ten outer-fold results in order r0f0 through r1f4 for one input/target repeat direction. '
             'The dotted vertical separator distinguishes the two repeated five-fold partitions. Gains compare independently selected joint or PaD models with the selected additive model in that fold. '
             'The dashed horizontal line marks no relative MSE improvement; negative values are retained. '
             'Folds are correlated because training data overlap, and directions reuse biological repeats. These twenty fold-direction evaluations are not twenty independent studies. '
             'Fold positivity counts, if reported elsewhere, are descriptive and are not independent-sample significance tests. '
             '\n中文：稳定性图。全部10个外折按固定顺序显示；折间相关，正反方向也复用同两批实验，不把20个折方向评价当作20项独立研究。')
    return save_figure(fig,out,'stability',caption),data


def factorial(metrics,contrasts,out):
    fig,(ax1,ax2)=plt.subplots(1,2,figsize=(12.8,5.05),layout='constrained')
    groups=[(arm,pc) for arm in ARMS for pc in [32,64]]
    x=np.array([0.,1.,2.45,3.45]);labels=[f'{pc} PCs\n{ARM_LABELS[arm]}' for arm,pc in groups]
    models=['PaD','joint','additive'];width=.22;maxval=0.;data=[]
    for j,model in enumerate(models):
        vals=[mean_mse(metrics,arm,f'{model}_PC{pc}') for arm,pc in groups]
        maxval=max(maxval,max(vals))
        bars=ax1.bar(x+(j-1)*width,vals,width,color=COLORS[model],label=LABELS[model],zorder=3)
        ax1.bar_label(bars,labels=[f'{value:.4f}' for value in vals],padding=3,fontsize=7.5,rotation=90)
        data.extend({'panel':'mean_mse','direction':arm,'pca':pc,'model':model,'mse':value} for (arm,pc),value in zip(groups,vals))
    ax1.set_ylim(0,max(maxval*1.29,1e-6));ax1.set_xticks(x,labels)
    ax1.set_ylabel('Mean out-of-fold MSE');ax1.set_title('A  Matched RNA dimension',loc='left')
    ax1.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,1.0),columnspacing=1.3,handlelength=1.2)
    ax1.axvline(1.72,color='#BAC3CB',linestyle=':',linewidth=.85);clean_axis(ax1)
    limit_values=[]
    for index,(arm,pc) in enumerate(groups):
        for j,(candidate,marker) in enumerate([('PaD','o'),('joint','s')]):
            point,lo,hi=gain_row(contrasts,arm,f'{candidate}_PC{pc}',f'additive_PC{pc}')
            xpos=x[index]+(-.10 if j==0 else .10)
            vinterval(ax2,xpos,point,lo,hi,COLORS[candidate],marker)
            limit_values.extend([point,lo,hi])
            data.append({'panel':'within_pc_gain','direction':arm,'pca':pc,'candidate':candidate,'baseline':'additive',
                         'gain_percent':point,'ci95_low_percent':lo,'ci95_high_percent':hi})
    ax2.axhline(0,color='#515A63',linestyle='--',linewidth=1.)
    ax2.axvline(1.72,color='#BAC3CB',linestyle=':',linewidth=.85)
    ax2.set_xticks(x,labels);ax2.set_xlim(-.45,3.9);ax2.set_ylim(*padded_limits(limit_values,min_pad=.8))
    ax2.set_ylabel('MSE reduction vs same-PC Additive (%)\nConditional 95% gene-node interval')
    ax2.set_title('B  Joint increment within each dimension',loc='left');clean_axis(ax2)
    ax2.legend(handles=[Line2D([],[],color=COLORS['PaD'],marker='o',linestyle='none',label='PaD vs Additive'),
                        Line2D([],[],color=COLORS['joint'],marker='s',linestyle='none',label='Joint vs Additive')],loc='upper left')
    fig.suptitle('RNA representation and joint modeling: comparisons kept separate',fontsize=13,fontweight='semibold')
    caption=('Representation-by-model comparisons. The 32-PC and 64-PC encodings use the same RNA measurement source. '
             'Left: PaD, ordinary joint, and source-additive models selected separately within each fixed RNA dimension, for both repeat directions. '
             'Right: PaD and joint gains relative to the additive model with that same number of PCs; these comparisons do not combine a 64-PC candidate with a 32-PC comparator. '
             'Intervals are conditional paired gene-node bootstrap percentile intervals. Changing representation dimension and changing the model class are distinct contrasts; this figure does not claim that their interaction has been established. '
             '\n中文：表示×模型图。在PC32和PC64内部各自比较加性、普通联合与PaD，避免把增加RNA信息维度的效果与联合利用效果混为一谈。')
    return save_figure(fig,out,'factorial',caption),data


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--scoring-dir',type=Path)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    root=args.root.resolve();score_dir=(args.scoring_dir or root/'scoring').resolve()
    out=(args.out or root/'figures').resolve()
    metrics,contrasts,folds,source=load_scores(score_dir)
    style();out.mkdir(parents=True,exist_ok=True)
    output_files=[];numeric={}
    files,numeric['main_evidence']=main_evidence(metrics,contrasts,out,source['n_pairs']);output_files.extend(files)
    files,numeric['stability']=stability(folds,out);output_files.extend(files)
    files,numeric['factorial']=factorial(metrics,contrasts,out);output_files.extend(files)
    numeric_file=out/'figure_numeric_data.json';dump(numeric_file,numeric);output_files.append(numeric_file)
    manifest={'status':'complete','source':source,'figure_code_sha256':sha(__file__),
              'formats':['PNG 300 dpi','editable SVG','vector PDF'],'font':'DejaVu Sans',
              'figure_data_are_copied_from_scored_tables':True,'models_refit_or_reselected':False,
              'files':[{'file_name':p.name,'bytes':p.stat().st_size,'sha256':sha(p)} for p in output_files]}
    dump(out/'figure_manifest.json',manifest)
    print(json.dumps({'figures':str(out),'status':'complete','data_source_hashes':source['table_sha256']},indent=2))


if __name__=='__main__':main()
