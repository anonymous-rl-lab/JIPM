"""Conditionally reweight anchors, keeping every nomination, candidate and hit fixed."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def to_numerical_flag(x):
    if pd.api.types.is_bool_dtype(x) or pd.api.types.is_numeric_dtype(x):
        f=x.astype(float)
    else:
        f=x.astype(str).str.lower().map({'true':1.,'false':0.,'1':1.,'0':0.})
    if f.isna().any() or not f.isin([0.,1.]).all(): raise ValueError('Non-binary endpoint')
    return f


def boot(frame, key, anchor_col='anchor', size=10000, seed=284018):
    data=frame.copy()
    for name in [key[0],key[1]]:
        data[name]=to_numerical_flag(data[name])
    batch_dir=sorted(set(zip(data.batch,data.direction)))
    genes=sorted(data[anchor_col].unique()); N=len(genes)
    catalogue=pd.Index(genes)
    if data.duplicated(['batch','direction',anchor_col]).any(): raise ValueError('Repeated task-anchor')
    diffs=np.zeros((N,len(batch_dir))); denom=np.zeros_like(diffs)
    for j,(b,r) in enumerate(batch_dir):
        sel=data[(data.batch==b)&(data.direction==r)]
        take=catalogue.get_indexer(sel[anchor_col])
        diffs[take,j]=sel[key[0]].to_numpy()-sel[key[1]].to_numpy()
        denom[take,j]=1.
    observed=diffs.sum(axis=0)/denom.sum(axis=0)
    w=np.random.default_rng(seed).exponential(size=(size,N))
    dist=(w@diffs)/(w@denom)
    batches=sorted(set(b for b,r in batch_dir)); bd=np.array([dist[:,[i for i,(b,r) in enumerate(batch_dir) if b==y]].mean(axis=1) for y in batches]).T
    obs_b=np.array([observed[[i for i,(b,r) in enumerate(batch_dir) if b==y]].mean() for y in batches])
    def pack(arr,obs):
        lo,hi=np.quantile(arr,[.025,.975]); return {'observed_delta':float(obs),'q025_delta':float(lo),'q975_delta':float(hi),'proportion_positive':float((arr>0).mean()),'proportion_equal_zero':float((arr==0).mean())}
    return {'n_unique_anchors':N,'ordered_tasks':[f'{b}/{r}' for b,r in batch_dir], 'per_task':{f'{b}/{r}':pack(dist[:,j],observed[j]) for j,(b,r) in enumerate(batch_dir)},'per_batch':{str(b):pack(bd[:,j],obs_b[j]) for j,b in enumerate(batches)},'equal_batch_direction_average':pack(bd.mean(axis=1),obs_b.mean()),'both_batch_positive':float(np.all(bd>0,axis=1).mean()),'all_directions_positive':float(np.all(dist>0,axis=1).mean()),'draws':size,'seed':seed}
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('ledger')
    parser.add_argument('destination')
    parser.add_argument('--anchor',default='anchor')
    parser.add_argument('--sr',default='sr_hit')
    parser.add_argument('--kpmf',default='kpmf_hit')
    args=parser.parse_args()
    ans=boot(pd.read_csv(args.ledger), (args.sr,args.kpmf),args.anchor)
    Path(args.destination).write_text(json.dumps(ans,indent=2))
