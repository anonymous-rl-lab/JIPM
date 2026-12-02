#!/usr/bin/env python3
"""Scientific plots from compact executed results; no training or new sampling."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,'axes.labelsize':9,
 'xtick.labelsize':8,'ytick.labelsize':8,'axes.spines.top':False,'axes.spines.right':False,
 'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white'})

def save(fig,name):
    fig.savefig(R/'figures'/f'{name}.pdf',bbox_inches='tight')
    fig.savefig(R/'figures'/f'{name}.png',dpi=250,bbox_inches='tight');plt.close(fig)

def main():
    t=pd.read_csv(R/'evidence/executed/formal_summary.csv')
    bg=pd.read_csv(R/'evidence/executed/background/paired_changes.csv')
    fig,ax=plt.subplots(figsize=(5.7,2.65));x=np.arange(3)
    ax.plot(x,bg.auc_joint,'o-',color='black',lw=1.4,ms=4,label='JIPM')
    ax.plot(x,bg.auc_additive,'s--',color='.5',lw=1.4,ms=4,label='Matched additive')
    for xx,jj,aa in zip(x,bg.auc_joint,bg.auc_additive):
        ax.annotate(f'{jj:.3f}',(xx,jj),xytext=(0,7 if jj>aa else -14),textcoords='offset points',ha='center',fontsize=8)
        ax.annotate(f'{aa:.3f}',(xx,aa),xytext=(0,-14 if jj>aa else 7),textcoords='offset points',ha='center',fontsize=8,color='.35')
    ax.set_xticks(x,['100%','50%','0%']);ax.set_ylim(.66,.925)
    ax.set(ylabel='Jonikas reference AUROC',xlabel='Pairs permitted original complete context')
    ax.legend(frameon=False,fontsize=8,loc='upper center')
    ax.set_title('Fixed background availability: all 168 records',loc='left',weight='bold')
    fig.subplots_adjust(left=.13,right=.97,bottom=.24,top=.84)
    save(fig,'figureS3_availability')

    fig,axes=plt.subplots(1,2,figsize=(7.7,2.65))
    rho=np.linspace(-.85,.85,401)
    for ax,b,title,pairs in zip(axes,[.5,0.],['a  Conditional redundancy','b  Shared-noise removal'],[[('B2',.5),('B3',-.5)],[('B4',0.),('B5',.8)]]):
        d=(b-rho)/np.sqrt(1-rho*rho)
        ax.axhline(norm.cdf(-1),color='.55',ls='--',lw=1.2,label='P Bayes risk')
        ax.plot(rho,norm.cdf(-np.hypot(1,d)),color='black',lw=1.4,label='Joint Bayes risk')
        for i,(sc,rr) in enumerate(pairs):
            sub=t[(t.level=='ideal')&(t.family=='joint')&(t.scenario==sc)].sort_values('seed')
            ax.scatter(np.full(3,rr),sub.error_rate,marker='x',s=24,color='black',zorder=4,label='Fitted joint (3 seeds)' if i==0 else None)
            ax.text(rr-.035,sub.error_rate.max()+.008,sc,ha='right',fontsize=8)
        ax.set(xlabel='Noise correlation rho',ylabel='Direction error',xlim=(-.85,.89),ylim=(-.005,.235))
        ax.set_title(title,loc='left',weight='bold');ax.legend(frameon=False,fontsize=7,loc='upper left')
    fig.subplots_adjust(left=.09,right=.99,bottom=.24,top=.86,wspace=.33)
    save(fig,'figureS1_conditional')
    print('Created Figure S1 and Figure S5.')

if __name__=='__main__':main()
