"""Nominate one partner per anchor, excluding all query pairs from dose-response training."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from itertools import product

for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np
import pandas as pd
from scipy.linalg import eigh, solve

RANKS=(0,4,12)
LAMBDAS=(8,64)
WEIGHTS=(0.,.5,1.)
GRID=list(product(RANKS,LAMBDAS,WEIGHTS))
ID=['anchor_id','anchor','partner_id','partner','pair_id']
TASK=['source_year','target_year','input_rep','scope']
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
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

def fit_hist(df,genes,rep,lam):
    n=len(genes)
    a=genes.get_indexer(df.hgnc_a); b=genes.get_indexer(df.hgnc_b)
    assert (a>=0).all() and (b>=0).all() and (a!=b).all()
    y=df[f'rho{rep}'].to_numpy()
    cnt=np.bincount(np.r_[a,b],minlength=n)
    intercept=y.mean()
    gram=np.diag(cnt.astype(float)+lam)
    np.add.at(gram,(a,b),1);np.add.at(gram,(b,a),1)
    rhs=np.bincount(a,weights=y-intercept,minlength=n)+np.bincount(b,weights=y-intercept,minlength=n)
    # Unpenalized intercept via a centred Gram for columns with nonzero means.
    gram-=np.outer(cnt,cnt)/len(y)
    beta=solve(gram,rhs,assume_a='pos',check_finite=False)
    intercept-=cnt@beta/len(y)
    mean=intercept+beta[:,None]+beta[None,:]
    err=np.zeros_like(mean); obs=np.zeros(mean.shape,bool)
    err[a,b]=err[b,a]=y-mean[a,b];obs[a,b]=obs[b,a]=True
    return {r:mean+spectral_completed(err,r,obs) if r else mean for r in RANKS}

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

def single_prior(pool,single):
    a=pool.anchor_id.map(single).fillna(single.median()).to_numpy()
    b=pool.partner_id.map(single).to_numpy()
    if not np.isfinite(b).all(): raise ValueError('Unobserved required partner single')
    return a+b

def predict_ranks(fits,params,reps,indices,single_preds):
    rank,lam,w=params
    a,b,start,n,start_per_row=indices
    rr=[]
    for r in reps:
        y=(1-w)*single_preds[r]+w*fits[r,lam][rank][a,b]
        rr.append(ord_rank(y,a,start_per_row))
    return np.max(rr,axis=0),np.sum(rr,axis=0)

def best_rows(criteria,secondary,indices, allowed=None, tie=None):
    a,b,start,_,_=indices
    rows=np.arange(len(a)) if allowed is None else np.flatnonzero(allowed)
    if tie is None: tie=np.zeros(len(a))
    ix=rows[np.lexsort((b[rows],tie[rows],secondary[rows],criteria[rows],a[rows]))]
    first=ix[np.r_[True,np.diff(a[ix])!=0]]
    assert len(first)==len(start)
    return first

def tune(train,genes,singles, tasks):
    totals={}
    foldmap=train.pair_id.map(fold_id)
    for fold in range(5):
        source=train.loc[foldmap!=fold]
        valid=train.loc[foldmap==fold]
        assert not set(source.pair_id)&set(valid.pair_id)
        allreps=sorted(set().union(*tasks))
        fits={(r,l):fit_hist(source,genes,r,l) for r in allreps for l in LAMBDAS}
        for reps in tasks:
            p=base_pool(valid,singles,reps)
            ix=setup(p,genes); a,b,starts,n,z=ix
            priors={r:single_prior(p,singles[r]) for r in reps}
            observed=[ord_rank(p[f'rho{r}'].to_numpy(),a,z) for r in reps]
            worst=np.max(observed,axis=0)
            success=(worst<=((n+9)//10)) & p[[f'rho{r}' for r in reps]].lt(0).all(axis=1).to_numpy()
            for params in GRID:
                ranks,summed=predict_ranks(fits,params,reps,ix,priors)
                choice=best_rows(ranks,summed,ix)
                row=totals.setdefault((reps,params),[0,0.0,0])
                row[0]+=int(success[choice].sum())
                row[1]+=(worst[choice]/n[choice]).sum()
                row[2]+=len(choice)
    chosen={};rows=[]
    for reps in tasks:
        def grade(par):
            succ,dist,denom=totals[reps,par];rank,lam,w=par
            return succ,-dist,-rank,-w,lam
        chosen[reps]=max(GRID,key=grade)
        for par in GRID:
            s,d,n=totals[reps,par]
            rows.append(dict(replicates=''.join(map(str,reps)),rank=par[0],ridge=par[1],weight=par[2],source_hits=s,source_slots=n,mean_worst_rank_fraction=d/n,selected=par==chosen[reps]))
    return chosen, rows

def query_pools(year,inputs):
    featurefile=inputs/f'features_{year}.csv.gz'
    q=pd.read_csv(featurefile,float_precision='round_trip')
    opposite=pd.read_csv(inputs/f'features_{4045-year}.csv.gz',usecols=['anchor_id','partner_id','input_rep'])
    key=['anchor_id','partner_id']; cnt=q.groupby(key).size().rename('cnt').to_frame()
    joint=cnt.join(opposite.groupby(key).size().rename('cnt_other'),how='inner')
    allowed=joint[(joint.cnt==2)&(joint.cnt_other==2)].reset_index()[key]
    cross=q.merge(allowed,on=key,validate='many_to_one').groupby(ID,as_index=False)[['full','single']].mean()
    pools={(1,2):cross}
    for r in [1,2]: pools[(r,)]=q[q.input_rep.eq(r)].copy()
    for reps,p in list(pools.items()):
        p=p[p.groupby('anchor_id').partner_id.transform('size')>=10].sort_values(key).reset_index(drop=True)
        g=p.groupby('anchor_id',sort=False)
        p['full_rank']=g.full.rank(method='first');p['single_rank']=g.single.rank(method='first')
        p['shortlisted']=p.full_rank.le(3)|p.single_rank.le(3)
        pools[reps]=p
    return pools,set(q.pair_id)|set(opposite.anchor_id.where(opposite.anchor_id<opposite.partner_id,opposite.partner_id)+'|'+opposite.partner_id.where(opposite.anchor_id<opposite.partner_id,opposite.anchor_id))

def main(args):
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    manifest={}; all_picks=[]
    for year in [2022,2023]:
        # No target-year assay tables or held-out labels are opened.
        path=args.train_dir/f'base_train_{year}.csv.gz'
        train=pd.read_csv(path,usecols=['hgnc_a','hgnc_b','group','pair_id','rho1','rho2'],float_precision='round_trip')
        assert train.pair_id.is_unique and set(train.group)<={'train','development'}
        pools,blocked=query_pools(year,args.inputs)
        assert not set(train.pair_id)&blocked and len(train)=={2022:36807,2023:35408}[year]
        genes=pd.Index(sorted(set(train.hgnc_a)|set(train.hgnc_b)|set.union(*(set(p.partner_id)|set(p.anchor_id) for p in pools.values()))))
        single={r:observed_parent(year,r,args.singles) for r in (1,2)}
        selected,rows=tune(train,genes,single,list(pools))
        trace=out/f'source_cv_{year}.csv'
        pd.DataFrame(rows).to_csv(trace,index=False)
        fits={(r,l):fit_hist(train,genes,r,l) for r in (1,2) for l in set(p[1] for p in selected.values())}
        for reps,p in pools.items():
            par=selected[reps];index=setup(p,genes);sg={r:single_prior(p,single[r]) for r in reps}
            for method,params,restrict in [('base_training_prior',par,True),('base_no_pair',(0,*par[1:]),True),('base_fullpool',par,False)]:
                rk,summed=predict_ranks(fits,params,reps,index,sg)
                selected_ix=best_rows(rk,summed,index,p.shortlisted.to_numpy() if restrict else None,p.full_rank.to_numpy())
                picks=p.iloc[selected_ix][ID+['full_rank','single_rank']].copy()
                picks['source_year']=year;picks['method']=method
                picks['scope']='cross' if len(reps)==2 else 'within'
                picks['target_year']=4045-year if len(reps)==2 else year
                picks['input_rep']=0 if len(reps)==2 else reps[0]
                all_picks.append(picks)
        manifest[year]={'source_training_sha256':sha(path),'source_rows':len(train),'blocked_query_overlap':0,'query_pairs_checked':len(blocked),'source_cv_sha256':sha(trace),'settings':{str(k):v for k,v in selected.items()}}
    result=pd.concat(all_picks,ignore_index=True).sort_values(TASK+['method','anchor_id'])
    assert not result.duplicated(TASK+['method','anchor_id']).any()
    sizes=result.groupby(['scope','method']).size().to_dict()
    assert all(v==(582 if s=='cross' else 1174) for (s,m),v in sizes.items())
    path=out/'base_nominations.csv'
    result.to_csv(path,index=False)
    manifest['model_sha256']=sha(Path(__file__));manifest['nominations_sha256']=sha(path);manifest['protocol_sha256']=sha(Path(__file__).with_name('PROTOCOL.md'))
    (out/'seal.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train-dir',required=True,type=Path);p.add_argument('--inputs',required=True,type=Path);p.add_argument('--singles',required=True,type=Path);p.add_argument('--out',required=True,type=Path)
    main(p.parse_args())
