"""Comparator using only measured past outcomes; same-pair future-batch forecast."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from repeat_benefit import load, genes
from threadpoolctl import threadpool_limits

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ledger',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    cells, pairs=load(args.ledger)
    a,b,names,_,_=genes(cells[2022,1])
    draws=np.random.default_rng(20261130).multinomial(len(names),np.full(len(names),1/len(names)),size=2000)
    w=draws[:,a]*draws[:,b]
    rows=[]
    for src,dst in ((2022,2023),(2023,2022)):
        h=(cells[src,1].observed+cells[src,2].observed)/2
        mid=(cells[src,1].pred_sync+cells[src,1].pred_ind+cells[src,2].pred_sync+cells[src,2].pred_ind)/4
        losses={}
        for rep in (1,2):
            c=cells[dst,rep]
            residual_rule=np.where((h-mid)*(c.pred_sync-c.pred_ind)>0, c.pred_sync,c.pred_ind)
            forecasts=dict(history=h, always_align=c.pred_sync, history_align_midpoint=(h+c.pred_sync)/2, route=residual_rule)
            losses[rep]=pd.DataFrame({k:(v-c.observed)**2 for k,v in forecasts.items()})
        losses[0]=(losses[1]+losses[2])/2
        for rep,s in losses.items():
            n=float(s.route.mean())
            for m in ['history','always_align','history_align_midpoint']:
                draws_pct=100*(1-(w@s.route)/(w@s[m]))
                lo,hi=np.quantile(draws_pct,[.025,.975])
                rows.append(dict(source=src,target=dst,rep=rep,baseline=m,route_mse=n,baseline_mse=s[m].mean(),
                                 pct_route_vs_baseline=100*(1-n/s[m].mean()),lo=lo,hi=hi))
    pd.DataFrame(rows).to_csv(args.out,index=False)
if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
