"""Secondary diagnostic specified after the primary cross-batch audit. No free parameter."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from repeat_benefit import load, BATCHES
from threadpoolctl import threadpool_limits

def main(args):
    cells,keys=load(args.ledger)
    first=cells[2022,1]
    genes,idx=np.unique(np.r_[first.hgnc_a,first.hgnc_b],return_inverse=True)
    ia,ib=np.split(idx,2)
    rng=np.random.default_rng(20261130)
    draws=rng.multinomial(len(genes),np.full(len(genes),1/len(genes)),2000)
    w=draws[:,ia].astype(float)*draws[:,ib]
    pairs=first[['gene_a','gene_b','hgnc_a','hgnc_b']].copy()
    report=[]
    ys={}
    for yr in BATCHES:
        s=[]
        for d in (1,2):
            f=cells[yr,d]
            delta=f.pred_sync-f.pred_ind
            mid_res=f.observed-(f.pred_sync+f.pred_ind)/2
            check=abs(f.gain-2*delta*mid_res).max()
            assert check<1e-12
            s.append(mid_res.to_numpy())
        ys[yr]=np.mean(s,axis=0)
        pairs[f'mean_midpoint_residual_{yr}']=ys[yr]
    for src,dst in ((2022,2023),(2023,2022)):
        errors=[]
        for d in (1,2):
            f=cells[dst,d]
            delta=f.pred_sync-f.pred_ind
            decide=delta.to_numpy()*ys[src]>0
            errors.append(np.stack([f.sync_se.to_numpy(),np.where(decide,f.sync_se,f.ind_se)]))
            pairs[f'aligned_target_{dst}_D{d}']=decide
            pairs[f'gain_vs_always_align_{dst}_D{d}']=errors[-1][0]-errors[-1][1]
        for d,a in zip((1,2,0),[*errors,np.mean(errors,axis=0)]):
            pct=100*(1-a[1].mean()/a[0].mean())
            bs=100*(1-(w@a[1])/(w@a[0]))
            lo,hi=np.quantile(bs,[.025,.975])
            report.append(dict(source=src,target=dst,target_rep=d,n=len(keys),
                              always_align_mse=a[0].mean(),policy_mse=a[1].mean(),
                              percent_improvement=pct,lo=lo,hi=hi,
                              source_target_mean_residual_spearman=spearmanr(ys[src],ys[dst]).statistic))
    pairs.to_csv(args.out/'secondary_residual_pair_ledger.csv.gz',compression={'method':'gzip','mtime':0})
    pd.DataFrame(report).to_csv(args.out/'secondary_residual_policy.csv',index=False)
    print(pd.DataFrame(report).to_string(index=False))
if __name__=='__main__':
    c=argparse.ArgumentParser(description=__doc__)
    c.add_argument('ledger',type=Path)
    c.add_argument('out',type=Path)
    a=c.parse_args()
    with threadpool_limits(1):
        main(a)
