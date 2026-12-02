#!/usr/bin/env python3
"""Supplementary Figures S2 and S3: analytic model predictions and frozen yeast evidence."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import norm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white'})

def save(fig,name):
    fig.savefig(R/'figures'/f'{name}.pdf',bbox_inches='tight')
    fig.savefig(R/'figures'/f'{name}.png',dpi=250,bbox_inches='tight')
    plt.close(fig)

def main():
    report=json.loads((R/'verification/verification_results.json').read_text())
    fig,axes=plt.subplots(1,3,figsize=(8.3,2.6))
    x=np.linspace(-3.5,3.5,501);a=.5
    ax=axes[0]
    ax.plot(x,.5*norm.pdf(x-a),color='black',lw=1.5,label=r'$C=+1$')
    ax.plot(x,.5*norm.pdf(x+a),color='.45',ls='--',lw=1.5,label=r'$C=-1$')
    ax.fill_between(x,0,.5*np.minimum(norm.pdf(x-a),norm.pdf(x+a)),color='.83')
    ax.text(0,.045,r'$e=\Phi(-a)$',ha='center',fontsize=10)
    ax.set(xlabel=r'Complete-P background coordinate $\bar X$',ylabel='Prior-weighted density',ylim=(0,.235))
    ax.set_xticks([-3,0,3]);ax.set_yticks([0,.1,.2]);ax.legend(frameon=False,fontsize=7.5,loc='upper left')
    ax.set_title('a  Complete-input overlap',loc='left',weight='bold')
    ax=axes[1];ds=np.linspace(0,3,301)
    for aa,ls,col in [(0.,'-','black'),(.5,'--','.35'),(1.5,':','.55')]:
        ax.plot(ds,norm.cdf(-np.hypot(aa,ds)),ls=ls,color=col,lw=1.6,label=f'P separation a={aa:g}')
    ax.set(xlabel=r'Conditional separation $|d|$',ylabel='Joint Bayes direction error',ylim=(-.008,.52),xlim=(0,3))
    ax.legend(frameon=False,fontsize=7.5,loc='upper right');ax.set_title('b  Conditional benefit',loc='left',weight='bold')
    ax=axes[2];bs=np.linspace(0,3,301)
    for aa,ls,col in [(0.,'-','black'),(.5,'--','.35'),(1.,':','.55')]:
        bound=norm.cdf(np.sqrt(2)*np.hypot(aa,bs))-1+norm.cdf(-aa)**2/2
        ax.plot(bs,bound,ls=ls,color=col,lw=1.6,label=f'a={aa:g}')
    ax.axhline(0,color='.65',lw=.7);ax.axvline(2,color='.7',lw=.7,ls=':')
    ax.set(xlabel=r'D background separation $b$ ($\rho=0$)',ylabel='Joint minus additive AUROC bound',ylim=(-.4,.15),xlim=(0,3))
    ax.legend(frameon=False,fontsize=7.5,loc='lower right');ax.set_title('c  Certified separation',loc='left',weight='bold')
    fig.subplots_adjust(left=.065,right=.99,bottom=.25,top=.84,wspace=.5)
    save(fig,'figure1_mechanism')

    fig,axes=plt.subplots(1,2,figsize=(7.7,2.65),gridspec_kw={'width_ratios':[1,1]})
    a=axes[0];records=[r for r in report['metrics'] if r['dataset']=='KEGG' and r['method']!='P']
    # Restore the main-table order explicitly.
    records=sorted(records,key=lambda r:['V4','A_match','A_rbf'].index(r['method']))
    x=np.arange(3)
    a.bar(x-.16,[r['auroc'] for r in records],.3,color='.18',label='AUROC')
    a.bar(x+.16,[r['ap'] for r in records],.3,facecolor='white',edgecolor='.3',label='AP')
    a.set_xticks(x,['Joint','Matched','RBF']);a.set_ylim(0,1.08);a.set_ylabel('Jonikas score')
    for i,r in enumerate(records):a.text(i-.16,r['auroc']+.025,f"{r['auroc']:.3f}",ha='center',fontsize=8)
    a.legend(frameon=False,loc='upper left',bbox_to_anchor=(-.04,1.07),fontsize=8,ncol=2)
    a.set_title('a  Frozen procedures',loc='left',weight='bold',fontsize=10,pad=24)
    a=axes[1];cells=pd.read_csv(R/'evidence/observed_P_sign_background_cells.csv')
    cells=cells[(cells.dataset=='KEGG')&(cells.axis=='third_double_residual_correlation')]
    for state,style,mark,col,name in [(0,'--','s','.5','Low correlation'),(1,'-','o','black','High correlation')]:
        d=cells[cells.state==state].sort_values('P_positive')
        ys=d.positive_rate.to_numpy();a.plot([0,1],ys,ls=style,marker=mark,color=col,lw=1.3,ms=5,label=name)
        for i,rr in enumerate(d.itertuples()):
            dy=.016 if state==0 else (-.035 if i==0 else .016)
            a.text(i,ys[i]+dy,f'{rr.positive}/{rr.n}',ha='center',fontsize=9,color=col)
    a.set(xlim=(-.3,1.3),ylim=(-.01,.35),ylabel='Positive-reference fraction')
    a.set_xticks([0,1],['Negative P','Positive P']);a.set_yticks([0,.1,.2,.3]);a.legend(frameon=False,fontsize=7.8,loc='upper left')
    a.set_title('b  Observed association',loc='left',weight='bold',fontsize=10,pad=24)
    fig.subplots_adjust(left=.07,right=.99,bottom=.23,top=.78,wspace=.62)
    save(fig,'figure2_evidence')


if __name__ == "__main__": main()
