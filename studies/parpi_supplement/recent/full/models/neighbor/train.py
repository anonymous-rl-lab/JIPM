"""Source-only local residual profile model with nested unordered-pair selection."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import argparse
from itertools import combinations
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.linalg import solve
from source_util import spectral_completed, base_pool, setup, ord_rank, best_rows, fold_id, observed_parent

IDS=['anchor_id','anchor','partner_id','partner','pair_id']
TASK=['scope','source_year','target_year','input_rep']
QUERY_COL=IDS+TASK+['full_rank','single_rank','shortlisted']
PROFILES=[(4,0.),(8,.5),(24,.5),(8,1.),(24,1.)]

def covariance_neighbor(err, obs, dots, norms, overlap, k):
    n=len(err)
    scale=np.sqrt(norms*norms.T)
    sim=np.divide(dots,scale,out=np.zeros_like(scale),where=scale>1e-12)
    sim *= overlap/(overlap+20)
    sim[overlap<8]=0
    np.fill_diagonal(sim,0)
    ix=np.argsort(-np.abs(sim),axis=1,kind='stable')[:,:k]
    weight=np.zeros_like(dots)
    chosen=sim[np.arange(n)[:,None],ix]
    np.put_along_axis(weight,ix,chosen*np.abs(chosen),axis=1)
    denom=np.abs(weight)@obs
    # Transfer standardized residual profiles to the receiving gene's scale.
    sd=np.sqrt(np.divide(np.sum(err**2,axis=1)+8*np.mean(err[obs.astype(bool)]**2),obs.sum(axis=1)+8))
    sd=np.maximum(sd,1e-8)
    transfer=(weight@(err/sd[:,None]))*sd[:,None]
    return np.divide(transfer+transfer.T,denom+denom.T,out=np.zeros_like(dots),where=(denom+denom.T)>1e-8)

def train_profiles(df,genes,rep):
    n=len(genes)
    a=genes.get_indexer(df.hgnc_a); b=genes.get_indexer(df.hgnc_b)
    y=df[f'rho{rep}'].to_numpy()
    if np.any(a==b) or min(a.min(),b.min())<0 or not np.isfinite(y).all(): raise ValueError('Invalid source profiles')
    cnt=np.bincount(np.r_[a,b],minlength=n)
    intercept=y.mean()
    gram=np.diag(cnt.astype(float)+8)
    np.add.at(gram,(a,b),1);np.add.at(gram,(b,a),1)
    rhs=np.bincount(a,weights=y-intercept,minlength=n)+np.bincount(b,weights=y-intercept,minlength=n)
    gram-=np.outer(cnt,cnt)/len(y)
    beta=solve(gram,rhs,assume_a='pos',check_finite=False)
    intercept-=cnt@beta/len(y)
    mean=intercept+beta[:,None]+beta[None,:]
    err=np.zeros_like(mean);obs=np.zeros_like(mean)
    err[a,b]=err[b,a]=y-mean[a,b];obs[a,b]=obs[b,a]=1.
    low=spectral_completed(err,4,obs.astype(bool))
    dots=err@err.T; norms=(err**2)@obs.T; over=obs@obs.T
    return mean,low,{k:covariance_neighbor(err,obs,dots,norms,over,k) for k in [8,24]}

def get_predictions(fits,scheme,ix,r):
    k,w=scheme
    mean,low,nn=fits[r]
    a,b=ix[:2]
    pred=(mean[a,b]+low[a,b]) if not w else mean[a,b]+(1-w)*low[a,b]+w*nn[k][a,b]
    return pred

def score_options(fits,reps,ix):
    a,b,start,n,z=ix
    for m,scheme in enumerate(PROFILES):
        preds=[get_predictions(fits,scheme,ix,r) for r in reps]
        ranks=np.stack([ord_rank(p,a,z) for p in preds])
        rr=np.log(ranks)
        for eta in ([0.,.5] if len(reps)>1 else [0.]):
            score=rr.mean(axis=0)+eta*(rr.max(axis=0)-rr.min(axis=0))
            yield (m,eta),score,preds

def fold_metrics(valid,genes,singles,fits):
    records=[]
    for scope,rep in [('cross',0),('within',1),('within',2)]:
        reps=[1,2] if rep==0 else [rep]
        p=base_pool(valid,singles,reps); ix=setup(p,genes)
        a,b,start,n,z=ix
        baseline=np.mean([get_predictions(fits,PROFILES[0],ix,r) for r in reps],axis=0)
        single=np.mean([p.partner_id.map(singles[r]).to_numpy() for r in reps],axis=0)
        short=(ord_rank(baseline,a,z)<=3)|(ord_rank(single,a,z)<=3)
        truthreps=[1,2] if rep==0 else [3-rep]
        outcomes=np.stack([p[f'rho{r}'].to_numpy() for r in truthreps])
        true_ranks=np.stack([ord_rank(vals,a,z) for vals in outcomes])
        worst=true_ranks.max(axis=0)
        hit=((worst<=(n+9)//10)&(outcomes.max(axis=0)<0)) if rep==0 else worst==1
        for (m,eta),scores,_ in score_options(fits,reps,ix):
            pick=best_rows(scores,np.zeros(len(p)),ix,allowed=short)
            records.append(dict(scope=scope,input_rep=rep,option=m,eta=eta,hits=int(hit[pick].sum()),slots=len(pick),rankloss=float((worst[pick]/n[pick]).sum())))
    return records

def choose(df):
    keys=['scope','input_rep','option','eta']
    scores=df.groupby(keys,as_index=False)[['hits','rankloss','slots']].sum()
    scores=scores.sort_values(['scope','input_rep','hits','rankloss','option','eta'],ascending=[True,True,False,True,True,True])
    return scores.drop_duplicates(['scope','input_rep'])

def fit_year(year,source,out,queries):
    f=source/f'base_train_{year}.csv.gz'
    d=pd.read_csv(f,usecols=['hgnc_a','hgnc_b','pair_id','group','rho1','rho2'])
    assert set(d.group)<=set(['train','development']) and d.pair_id.is_unique
    forbidden=set().union(*[set(t.pair_id) for t in queries.values()])
    source_n=len(d); d=d[~d.pair_id.isin(forbidden)].copy()
    q=queries[year]
    g=pd.Index(sorted(set(d.hgnc_a)|set(d.hgnc_b)|set(q.anchor_id)|set(q.partner_id)))
    singles={r:observed_parent(year,r,source/'partner_singles.csv') for r in [1,2]}
    folds=d.pair_id.map(fold_id)
    grid=[];nested=[]
    for size in [1,2]:
        for exclude in combinations(range(5),size):
            tr=d[~folds.isin(exclude)]
            fits={r:train_profiles(tr,g,r) for r in [1,2]}
            for valid_f in exclude:
                other=next((x for x in exclude if x!=valid_f),-1)
                va=d[folds.eq(valid_f)]
                assert set(va.pair_id).isdisjoint(tr.pair_id)
                rec=fold_metrics(va,g,singles,fits)
                for row in rec:
                    row.update(outer=other,valid=valid_f,source_year=year)
                grid.extend(rec)
    table=pd.DataFrame(grid)
    outer_results=table[table.outer.eq(-1)]
    for outer in range(5):
        hyp=choose(table[table.outer.eq(outer)])
        oo=outer_results[outer_results.valid.eq(outer)].merge(hyp[['scope','input_rep','option','eta']],on=['scope','input_rep','option','eta'])
        nested.append(oo)
    final=choose(outer_results)
    final['source_year']=year
    print(year,'source pairs',len(d),'excluded',source_n-len(d),'selected',final.to_string(index=False),flush=True)
    table.to_csv(out/f'source_tuning_{year}.csv.gz',index=False)
    pd.concat(nested).to_csv(out/f'source_nested_{year}.csv',index=False)
    final.to_csv(out/f'source_choice_{year}.csv',index=False)
    fits={r:train_profiles(d,g,r) for r in [1,2]}
    output=[]
    for (scope,rep),p in q.groupby(['scope','input_rep']):
        p=p.sort_values(['anchor_id','partner_id']).reset_index(drop=True)
        assert not p.duplicated(['anchor_id','partner_id']).any()
        ix=setup(p,g); a,b,start,n,z=ix
        cfg=final[(final.scope==scope)&(final.input_rep==rep)].iloc[0]
        reps=[1,2] if not rep else [rep]
        for (m,eta),score,preds in score_options(fits,reps,ix):
            if m==cfg.option and eta==cfg.eta:
                s=p.loc[p.shortlisted,IDS+TASK+['full_rank','single_rank']].copy()
                s['score']=score[p.shortlisted.to_numpy()]
                for r,pred in zip(reps,preds):
                    s[f'pred_rho{r}']=pred[p.shortlisted.to_numpy()]
                s['rank_neighbor']=s.groupby('anchor_id').score.rank(method='first').astype(int)
                output.append(s)
                break
    return pd.concat(output),dict(year=year,pairs=len(d),removed_query_pairs=source_n-len(d),union_query_pairs=len(forbidden),unique_genes=len(g))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',type=Path,required=True);ap.add_argument('--candidate-dir',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    ar=ap.parse_args();out=ar.out;out.mkdir(exist_ok=True,parents=True)
    queries={y:pd.read_csv(ar.candidate_dir/f'candidates_{y}.csv.gz',usecols=QUERY_COL) for y in [2022,2023]}
    scores=[]; receipts=[]
    for year in [2022,2023]:
        sc,re=fit_year(year,ar.source,out,queries);scores.append(sc);receipts.append(re)
    score=pd.concat(scores,ignore_index=True).sort_values(TASK+['anchor_id','rank_neighbor']).reset_index(drop=True)
    score['method']='neighbor'
    assert not score.duplicated(TASK+['anchor_id','partner_id']).any()
    score.to_csv(out/'candidate_scores.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    noms=score[score.rank_neighbor.eq(1)]
    assert len(noms)==1756
    noms.to_csv(out/'nominations.csv',index=False)
    (out/'source_receipts.json').write_text(json.dumps(receipts,indent=2))
if __name__=='__main__': main()
