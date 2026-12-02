#!/usr/bin/env python3
"""Plot the completed frozen scores without fitting or choosing any model."""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ORDER=['PaD','PaD_ATR_locked','ordinary_joint','strong_additive','D_HGB',
       'EMF_b_raw_endpoint','KEMF_b_raw_endpoint','NGMC_raw_endpoint',
       'EMF_b_natural_transport_residual','KEMF_b_natural_transport_residual',
       'NGMC_natural_transport_residual','best_external','calibrated_natural','natural']
LABELS={'PaD':'PaD (development selected)','PaD_ATR_locked':'PaD (ATR fixed)',
        'ordinary_joint':'Ordinary joint kernel','strong_additive':'Strong additive kernel','D_HGB':'D-only HGB',
        'EMF_b_raw_endpoint':'EMF-b / endpoint','KEMF_b_raw_endpoint':'K-EMF-b / endpoint','NGMC_raw_endpoint':'NG-MC / endpoint',
        'EMF_b_natural_transport_residual':'EMF-b / residual','KEMF_b_natural_transport_residual':'K-EMF-b / residual',
        'NGMC_natural_transport_residual':'NG-MC / residual','best_external':'Best external (dev selected)',
        'calibrated_natural':'Calibrated natural','natural':'Natural transport'}

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--output',type=Path)
    a=p.parse_args();scores=a.root/'results/frozen_scores';out=a.output or a.root/'report/figures';out.mkdir(parents=True,exist_ok=True)
    done=json.loads((scores/'scoring_completion.json').read_text());assert done['status']=='PASS'
    for name in ['metrics_mean_directions.csv','paired_bootstrap_contrasts.csv']:
        assert sha(scores/name)==done['outputs_sha256'][name]
    m=pd.read_csv(scores/'metrics_mean_directions.csv');c=pd.read_csv(scores/'paired_bootstrap_contrasts.csv')
    m=m[(m.cohort=='full_RNA100') & (m.group=='primary_pair_test')]
    c=c[(c.cohort=='full_RNA100') & (c.group=='primary_pair_test') & (c.direction=='mean_two_directions')]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':13,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,2,figsize=(12.8,7.6),sharey=True)
    maximum=float(m.mse.max())*1.20;positions=np.arange(len(ORDER))
    for ax,year in zip(axes,[2023,2022]):
        d=m[m.batch.eq(year)].set_index('model').loc[ORDER]
        colors=['#c65628' if n=='PaD' else '#197a9a' if n.startswith(('EMF','KEMF','NGMC')) or n=='best_external' else '#9aa6ad' for n in ORDER]
        ax.barh(positions,d.mse,height=.64,color=colors)
        for y,value in zip(positions,d.mse):ax.text(value+maximum*.012,y,f'{value:.5f}',va='center',fontsize=8.8)
        ax.set_xlim(0,maximum);ax.set_xlabel('Mean squared error (lower is better)')
        ax.set_title(f'{year} '+('primary batch' if year==2023 else 'secondary batch')+f' | {int(d.n_pairs.iloc[0]):,} pairs',loc='left')
        ax.set_yticks(positions,[LABELS[n] for n in ORDER]);ax.grid(axis='x',color='#e7ecef',linewidth=.7);ax.set_axisbelow(True)
    axes[0].invert_yaxis();fig.suptitle('PARPi: held-out drug-treated endpoints',x=.02,ha='left',fontsize=17,fontweight='bold')
    fig.text(.02,.025,'Average of pairwise losses over D1 to Y2 and D2 to Y1. The best external family/form was selected on development data.\nThe same pair\'s DMSO double-perturbation is measured input; only its drug-treated target is held out.\nEndpoint: NTC-centered log2 count change. All 14 frozen entries are shown; best external is a declared alias.',fontsize=9,color='#45515c')
    fig.tight_layout(rect=[0,.115,1,.94]);fig.savefig(out/'primary_mse.png',dpi=240);fig.savefig(out/'primary_mse.svg');plt.close(fig)
    comparisons=['best_external','ordinary_joint','strong_additive','D_HGB','PaD_ATR_locked']
    fig,axes=plt.subplots(1,2,figsize=(12.8,4.8),sharey=True)
    use=c[c.comparator.isin(comparisons)];low=min(0.,float(use.relative_ci95_low_pct.min()));high=max(0.,float(use.relative_ci95_high_pct.max()));pad=max((high-low)*.1,1.)
    for ax,year in zip(axes,[2023,2022]):
        d=c[c.batch.eq(year)].set_index('comparator').loc[comparisons]
        for i,row in enumerate(d.itertuples()):
            ax.plot([row.relative_ci95_low_pct,row.relative_ci95_high_pct],[i,i],color='#197a9a',lw=2)
            ax.plot(row.relative_mse_improvement_pct,i,'o',color='#c65628',ms=6)
        ax.axvline(0,color='#667782',lw=1);ax.axvline(5,color='#a5afb5',lw=1,ls=':')
        ax.set_xlim(low-pad,high+pad);ax.set_yticks(np.arange(len(comparisons)),[LABELS[n] for n in comparisons]);ax.set_title(str(year),loc='left');ax.set_xlabel('PaD MSE improvement over comparator (%)')
        ax.grid(axis='x',color='#e7ecef',linewidth=.7);ax.set_axisbelow(True)
    axes[0].invert_yaxis();fig.suptitle('PaD contrasts: held-out drug-treated endpoints',x=.02,ha='left',fontsize=16,fontweight='bold')
    fig.text(.02,.025,'Positive favors PaD. Lines: 95% paired gene-node percentile intervals, 2,000 draws; conditional on fitted predictors.\nIntervals are unadjusted. Dotted line: the prespecified 5% working threshold.\nThe same pair\'s DMSO double-perturbation is measured input; only its drug-treated target is held out.',fontsize=9,color='#45515c')
    fig.tight_layout(rect=[0,.17,1,.93]);fig.savefig(out/'primary_contrasts.png',dpi=240);fig.savefig(out/'primary_contrasts.svg');plt.close(fig)
    manifest={'source_scoring_completion_sha256':sha(scores/'scoring_completion.json'),'plot_code_sha256':sha(__file__),
              'selection':'All 14 frozen entries in MSE chart; prespecified named contrasts in interval chart; no model selection from test scores',
              'files':{p.name:sha(p) for p in sorted(out.iterdir()) if p.suffix in ['.png','.svg']}}
    (out/'figure_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(manifest,indent=2))

if __name__=='__main__':main()
