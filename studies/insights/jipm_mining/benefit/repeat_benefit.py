"""Repeatability of a model's benefit on the same pairs across two batches."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

MODELS = ('sync','ind')
BATCHES = (2022,2023)

def load(file):
    raw = pd.read_csv(file, float_precision='round_trip')
    raw['delta'] = raw.pred_sync - raw.pred_ind
    raw['gain'] = (raw.pred_ind-raw.observed)**2 - (raw.pred_sync-raw.observed)**2
    if raw.duplicated(['year','rep','pair_id']).any():
        raise ValueError('Duplicate pair and direction')
    keys = sorted(set.intersection(*[set(r.pair_id) for _,r in raw.groupby(['year','rep'])]))
    cells = {}
    for (y,d),rows in raw.groupby(['year','rep']):
        c = rows.set_index('pair_id').loc[keys].copy()
        cells[y,d] = c
    assert len(keys)==6257 and len(cells)==4
    return cells,keys

def genes(c):
    names,idx = np.unique(np.r_[c.hgnc_a,c.hgnc_b],return_inverse=True)
    a,b = np.split(idx,2)
    gram = np.zeros((len(names),len(names)))
    for x,y in [(a,a),(b,b),(b,a),(a,b)]:
        np.add.at(gram,(x,y),1)
    fac = cho_factor(gram, lower=True, check_finite=True)
    inv = cho_solve(fac, np.eye(len(names)))
    leverage = inv[a,a]+inv[b,b]+2*inv[a,b]
    return a,b,names,fac,leverage

def gene_fit(x,a,b,ng,fac):
    rhs = np.bincount(a,weights=x,minlength=ng)+np.bincount(b,weights=x,minlength=ng)
    z = cho_solve(fac,rhs)
    return z[a]+z[b]

def q(x):
    return np.quantile(x,[.025,.975]).tolist()

def weighted_correlations(x,y,w):
    n = w.sum(axis=1)
    mx,my = (w@x)/n,(w@y)/n
    vx,vy = (w@(x*x))/n-mx*mx,(w@(y*y))/n-my*my
    return ((w@(x*y))/n-mx*my)/np.sqrt(vx*vy)

def main(args):
    cells,keys=load(args.ledger)
    first = cells[2022,1]
    a,b,names,fac,lev = genes(first)
    ng=len(names)
    draws = np.random.default_rng(20261130).multinomial(ng,np.full(ng,1/ng),size=2000)
    w = draws[:,a].astype(np.float64)*draws[:,b]
    n = w.sum(axis=1)
    each = {}
    for year in BATCHES:
        for var in ('gain','delta','sync_se','ind_se','observed'):
            y = np.stack([cells[year,i][var].to_numpy() for i in [1,2]])
            each[year,var] = y.mean(axis=0)
    correlations = []
    for var in ('gain','delta','observed'):
        for j,k in ((1,1),(1,2),(2,1),(2,2),(0,0)):
            x = cells[2022,j][var].to_numpy() if j else each[2022,var]
            y = cells[2023,k][var].to_numpy() if k else each[2023,var]
            xx,yy=rankdata(x),rankdata(y)
            for adjust in (False,True):
                if adjust:
                    X=xx-gene_fit(xx,a,b,ng,fac)
                    Y=yy-gene_fit(yy,a,b,ng,fac)
                else:
                    X,Y=xx,yy
                lo,hi=q(weighted_correlations(X,Y,w))
                correlations.append(dict(variable=var,source_rep=j,target_rep=k,rank_gene_effects_removed=adjust,
                                         r=np.corrcoef(X,Y)[0,1],lo=lo,hi=hi))
    results = []
    for src,dst in ((2022,2023),(2023,2022)):
        gain = each[src,'gain']
        pred = gene_fit(gain,a,b,ng,fac)
        gene_loo = (pred-lev*gain)/(1-lev)
        oldsign = gain>0
        targetsign = each[dst,'gain']>0
        for direction in (0,1,2):
            if direction:
                meas=cells[dst,direction]
                sy=meas.sync_se.to_numpy()
                ind=meas.ind_se.to_numpy()
            else:
                sy,ind=each[dst,'sync_se'],each[dst,'ind_se']
            masks = {'always_sync':np.ones(len(gain),bool),'always_independent':np.zeros(len(gain),bool),
                     'source_pair_sign':oldsign,'source_gene_loo':gene_loo>0}
            for strategy, mask in masks.items():
                loss=np.where(mask,sy,ind)
                change=sy-loss
                pct=100*(1-loss.mean()/sy.mean())
                bs=100*(1-(w@loss)/(w@sy))
                lo,hi=q(bs)
                results.append(dict(source=src,target=dst,target_rep=direction,strategy=strategy,
                                  n=len(gain),n_aligned=int(mask.sum()),mse=loss.mean(),gain_over_always_align=change.mean(),
                                  pct_over_always_align=pct,lo=lo,hi=hi,improved=int((change>0).sum()),worse=int((change<0).sum())))
        src_pos=(gain>0)
        if src==2022:
            delta=each[dst,'gain']
            g_22, g_23=each[2022,'gain'], each[2023,'gain']
            ledger=first[['gene_a','gene_b','hgnc_a','hgnc_b']].copy()
            ledger['gain_2022'],ledger['gain_2023']=g_22,g_23
            ledger['shift_2022'],ledger['shift_2023']=each[2022,'delta'],each[2023,'delta']
            ledger['parent_loo_gain_2022']=gene_loo
            for k,v in {'2022_only':(g_22>0)&(g_23<0),'2023_only':(g_22<0)&(g_23>0),
                        'both_positive':(g_22>0)&(g_23>0),'both_negative':(g_22<0)&(g_23<0)}.items():
                ledger.loc[v,'gain_sign']=k
            ledger.to_csv(args.out/'cross_batch_pairs.csv.gz',compression={'method':'gzip','mtime':0})
    ledger.gain_sign.value_counts().to_csv(args.out/'sign_agreement.csv')
    pd.DataFrame(correlations).to_csv(args.out/'rank_correlations.csv',index=False)
    pd.DataFrame(results).to_csv(args.out/'arm_selection.csv',index=False)
    print(pd.DataFrame(correlations).query('source_rep==0 and variable!="observed"').to_string(index=False))
    print(pd.DataFrame(results).query('source==2022 and target_rep==0').to_string(index=False))
    print(ledger.gain_sign.value_counts().to_string())

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('ledger',type=Path)
    cli.add_argument('out',type=Path)
    args=cli.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(1):
        main(args)
