"""Nominate one partner per anchor, excluding all query pairs from dose-response training."""
import hashlib
import numpy as np
import pandas as pd
from scipy.linalg import eigh


def fold_id(pair):
    return int(hashlib.sha256(pair.encode()).hexdigest(),16)%5

def observed_parent(yr,rep,file):
    s=pd.read_csv(file,usecols=['batch','input_rep','partner_id','partner_single'])
    s=s[(s.batch==yr)&(s.input_rep==rep)].dropna()
    if s.partner_id.duplicated().any(): raise ValueError('Duplicate parent single')
    return s.set_index('partner_id').partner_single

def spectral_completed(error, rank, present):
    current=error.copy()
    n=len(current)
    # eigh returns signed eigenvalues, allowing both signs of genetic association.
    for _ in range(4):
        values,basis=eigh(current,check_finite=False)
        ix=np.argsort(np.abs(values),kind='stable')[-rank:]
        fitted=(basis[:,ix]*(0.8*values[ix])) @ basis[:,ix].T
        current=np.where(present,error,fitted)
        np.fill_diagonal(current,0.)
    return fitted

def base_pool(train, singles, reps):
    x=train[['hgnc_a','hgnc_b','rho1','rho2']]
    p=pd.concat([x.rename(columns={'hgnc_a':'anchor_id','hgnc_b':'partner_id'}),x.rename(columns={'hgnc_b':'anchor_id','hgnc_a':'partner_id'})],ignore_index=True)
    for r in reps:
        p=p[p.partner_id.isin(singles[r].index)]
    n=p.groupby('anchor_id').partner_id.transform('size')
    return p[n>=10].sort_values(['anchor_id','partner_id']).reset_index(drop=True)

def setup(pool, genes):
    # Rows of each anchor are contiguous and tied scores use lexical partner ID.
    if not pool[['anchor_id','partner_id']].equals(pool.sort_values(['anchor_id','partner_id'])[['anchor_id','partner_id']]):
        raise ValueError('Pool sort order')
    a=genes.get_indexer(pool.anchor_id);b=genes.get_indexer(pool.partner_id)
    if min(a.min(),b.min())<0: raise ValueError('gene not covered')
    start=np.r_[0,np.flatnonzero(np.diff(a)!=0)+1]
    sizes=np.diff(np.r_[start,len(a)])
    n=np.repeat(sizes,sizes)
    a0=np.repeat(start,sizes)
    return a,b,start,n,a0

def ord_rank(values,a,start_per_row):
    order=np.lexsort((np.arange(len(a)),values,a))
    r=np.empty(len(a),int); r[order]=np.arange(len(a))+1-start_per_row
    return r

def best_rows(criteria,secondary,indices, allowed=None, tie=None):
    a,b,start,_,_=indices
    rows=np.arange(len(a)) if allowed is None else np.flatnonzero(allowed)
    if tie is None: tie=np.zeros(len(a))
    ix=rows[np.lexsort((b[rows],tie[rows],secondary[rows],criteria[rows],a[rows]))]
    first=ix[np.r_[True,np.diff(a[ix])!=0]]
    assert len(first)==len(start)
    return first

