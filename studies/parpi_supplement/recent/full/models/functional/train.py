"""Learn untreated-phenotype corrections from disjoint drug screens and nominate within sealed shortlists."""
import os
for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[name] = '1'
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.linalg import solve
from scipy.sparse.linalg import lsqr
from source_util import spectral_completed, ord_rank, observed_parent

TASK = ['scope','source_year','target_year','input_rep']
ID = ['anchor_id','anchor','partner_id','partner','pair_id']
NUM = ['dmso','epi','single_mean','single_gap','dispersion','logcoverage']
OPTIONS = [('base',0.)]+[(m,w) for m in ('global','parent') for w in (.25,.5,1.)]
LAMBDA = {2022:{0:8,1:64,2:8},2023:{0:64,1:8,2:64}}

def code(s, salt):
    return int.from_bytes(hashlib.sha256((salt+s).encode()).digest()[:8],'big')

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def baseline(data,n,rep,lam):
    a=data.a.to_numpy();b=data.b.to_numpy(); y=data[f'rho{rep}'].to_numpy()
    count=np.bincount(np.r_[a,b],minlength=n)
    mu=y.mean()
    gram=np.diag(count+float(lam))
    np.add.at(gram,(a,b),1);np.add.at(gram,(b,a),1)
    rhs=np.bincount(a,weights=y-mu,minlength=n)+np.bincount(b,weights=y-mu,minlength=n)
    gram-=np.outer(count,count)/len(y)
    beta=solve(gram,rhs,assume_a='pos',check_finite=False)
    mu-=count@beta/len(y)
    main=mu+beta[:,None]+beta[None,:]
    error=np.zeros_like(main);observed=np.zeros_like(main,dtype=bool)
    error[a,b]=error[b,a]=y-main[a,b]
    observed[a,b]=observed[b,a]=True
    return main+spectral_completed(error,4,observed)

def covariates(frame,rep,pred):
    basic=frame[[f'{key}{rep}' for key in NUM]].to_numpy()
    # Baseline is an offset; add only interactions of its level with measured functional context.
    return np.column_stack((basic,basic[:,0]*pred,basic[:,1]*pred,basic[:,4]*basic[:,1]))

def design(frame,covs,pred,center,sd,pmean,psd,n,model):
    z=np.clip((covs-center)/sd,-6,6)
    global_x=sparse.csr_matrix(np.column_stack((np.ones(len(frame)),z)))
    if model=='global':return global_x
    v=np.column_stack((z[:,1],z[:,0],np.clip((pred-pmean)/psd,-6,6)))
    a=frame.a.to_numpy();b=frame.b.to_numpy(); rows=np.r_[np.arange(len(a)),np.arange(len(b))]
    local=[sparse.coo_matrix((np.tile(v[:,k],2)*.5,(rows,np.r_[a,b])),shape=(len(frame),n)) for k in range(3)]
    return sparse.hstack([global_x,*local],format='csr')

def correct(tr,va,pred_tr,pred_va,rep,n):
    x=covariates(tr,rep,pred_tr);v=covariates(va,rep,pred_va)
    ctr=x.mean(axis=0); std=np.maximum(x.std(axis=0),1e-8)
    pmean=pred_tr.mean();psd=max(pred_tr.std(),1e-8)
    y=tr[f'rho{3-rep}'].to_numpy()-pred_tr
    ans={'base':np.zeros(len(va))}
    for model in ('global','parent'):
        X=design(tr,x,pred_tr,ctr,std,pmean,psd,n,model)
        V=design(va,v,pred_va,ctr,std,pmean,psd,n,model)
        coef=lsqr(X,y,damp=np.sqrt(32),atol=1e-9,btol=1e-9,iter_lim=250)[0]
        ans[model]=V@coef
    return ans

def predicted(tr,va,reps,lam,n,foldkey,cache):
    # Compute the rank-four offset for every fit-train observation out of fold.
    a,b=va.a.to_numpy(),va.b.to_numpy()
    offsets={}; correction={}
    for rep in reps:
        cfg=(foldkey,rep,lam)
        if cfg not in cache:
            subfold=tr.subfold.to_numpy()
            vtrain=np.full(len(tr),np.nan)
            for split in range(4):
                sm=subfold==split
                vt=tr.loc[sm]
                M=baseline(tr.loc[~sm],n,rep,lam)
                vtrain[sm]=M[vt.a,vt.b]
            cache[cfg]=(vtrain,baseline(tr,n,rep,lam))
        z,M=cache[cfg]
        offsets[rep]=M[a,b]
        correction[rep]=correct(tr,va,z,offsets[rep],rep,n)
    return offsets,correction

def source_panel(valid,q,singles,rep):
    reps=[rep] if rep else [1,2]
    a=valid.rename(columns={'hgnc_a':'anchor_id','hgnc_b':'partner_id'})
    b=valid.rename(columns={'hgnc_a':'partner_id','hgnc_b':'anchor_id','a':'b','b':'a'})
    p=pd.concat([a,b],ignore_index=True)
    for r in reps:p=p[p.partner_id.isin(singles[r].index)]
    degree=q.groupby('anchor_id').size()
    p=p[p.anchor_id.isin(degree.index)].copy()
    p['degree']=p.anchor_id.map(degree)
    p=p[p.groupby('anchor_id').pair_id.transform('size')>=p.degree].copy()
    p=p.sort_values(['anchor_id','sample_order','partner_id'])
    p=p[p.groupby('anchor_id').cumcount()<p.degree]
    assert (p.groupby('anchor_id').size()==degree.loc[sorted(p.anchor_id.unique())]).all()
    return p.sort_values(['anchor_id','partner_id']).reset_index(drop=True)

def rank(values,p):
    a=p.a.to_numpy(); starts=np.r_[0,np.flatnonzero(np.diff(a)!=0)+1]
    n=np.diff(np.r_[starts,len(p)])
    return ord_rank(np.asarray(values),a,np.repeat(starts,n))

def aggregate(ranks):
    r=np.stack(ranks);return np.max(r,axis=0)*1000+r.sum(axis=0)

def evaluate(p,offset,cor,reps,singles,external,method=None):
    if external:
        subset=p.shortlisted.to_numpy()
    else:
        sig=np.mean([p.partner_id.map(singles[r]).to_numpy() for r in reps],axis=0)
        subset=(rank(np.mean([offset[r] for r in reps],axis=0),p)<=3)|(rank(sig,p)<=3)
        obsreps=([1,2] if len(reps)==2 else [3-reps[0]])
        truth=[p[f'rho{r}'].to_numpy() for r in obsreps]
        worst=np.max([rank(y,p) for y in truth],axis=0)
        hit=(worst==1) if len(reps)==1 else (np.max(truth,axis=0)<0)&(worst<=(p.degree.to_numpy()+9)//10)
    records=[]
    for mdl,w in ([method] if external else OPTIONS):
        preds={r:offset[r]+w*cor[r][mdl] for r in reps}
        ranks=[rank(preds[r],p) for r in reps];score=aggregate(ranks)
        if external:
            result=p.loc[subset,TASK+ID+['full_rank','single_rank']].copy()
            result['score']=score[subset]
            for r,ra in zip(reps,ranks):
                result[f'pred_rho{r}']=preds[r][subset]
                result[f'pool_rank{r}']=ra[subset]
            result['rank_functional']=result.groupby('anchor_id',sort=False).score.rank(method='first').astype(int)
            result['model']=mdl;result['strength']=w;result['method']='functional'
            return result
        positions=np.flatnonzero(subset); ids=p.a.to_numpy()
        order=positions[np.lexsort((positions,score[positions],ids[positions]))]
        best=order[np.r_[True,np.diff(ids[order])!=0]]
        records.append(dict(model=mdl,strength=w,hits=int(hit[best].sum()),slots=len(best),rankloss=float(np.sum(worst[best]/p.degree.to_numpy()[best]))))
    return records

def train_year(year,args,queries,blocked):
    src=pd.read_csv(args.source/f'base_train_{year}.csv.gz',usecols=['hgnc_a','hgnc_b','pair_id','group','rho1','rho2'])
    assert src.pair_id.is_unique and set(src.group)<={'development','train'} and set(src.pair_id).isdisjoint(blocked)
    feat=pd.read_csv(args.features/f'features_{year}.csv.gz')
    assert feat.pair_id.is_unique
    src=src.merge(feat,on='pair_id',how='left',validate='one_to_one')
    q=queries[year].merge(feat,on='pair_id',how='left',validate='many_to_one')
    assert src.dmso1.notna().all() and q.dmso1.notna().all()
    genes=pd.Index(sorted(set(src.hgnc_a)|set(src.hgnc_b)|set(q.anchor_id)|set(q.partner_id)))
    n=len(genes);src['a']=genes.get_indexer(src.hgnc_a);src['b']=genes.get_indexer(src.hgnc_b)
    q['a']=genes.get_indexer(q.anchor_id);q['b']=genes.get_indexer(q.partner_id)
    src['outer']=src.pair_id.map(lambda p:code(p,'outer')%3)
    src['subfold']=src.pair_id.map(lambda p:code(p,'subfold')%4)
    src['sample_order']=src.pair_id.map(lambda p:code(p,'degree'))
    singles={r:observed_parent(year,r,args.source/'partner_singles.csv') for r in (1,2)}
    records=[]
    for f in range(3):
        tr=src[src.outer!=f]; valid=src[src.outer==f];cache={}
        for rep in (0,1,2):
            qhere=q[q.input_rep==rep]
            scope='within' if rep else 'cross';reps=[rep] if rep else [1,2]
            val=source_panel(valid,qhere,singles,rep)
            offset,cor=predicted(tr,val,reps,LAMBDA[year][rep],n,f,cache)
            for rec in evaluate(val,offset,cor,reps,singles,False):
                records.append(dict(source_year=year,scope=scope,input_rep=rep,fold=f,**rec))
    log=pd.DataFrame(records);log.to_csv(args.out/f'source_oof_{year}.csv',index=False)
    agg=log.groupby(['scope','input_rep','model','strength'],as_index=False)[['hits','slots','rankloss']].sum()
    agg.sort_values(['scope','input_rep','hits','rankloss','model','strength'],ascending=[True,True,False,True,True,True],inplace=True)
    cfg=agg.drop_duplicates(['scope','input_rep']).copy();cfg['source_year']=year
    cfg.to_csv(args.out/f'source_choice_{year}.csv',index=False)
    print(year,'source chosen',cfg.to_dict('records'),flush=True)
    result=[];cache={};diffs={}
    for conf in cfg.itertuples():
        rep=conf.input_rep;reps=[rep] if rep else [1,2]
        val=q[q.input_rep==rep].sort_values(['anchor_id','partner_id']).reset_index(drop=True)
        offset,cor=predicted(src,val,reps,LAMBDA[year][rep],n,'all',cache)
        for j,r in enumerate(reps):
            gap=np.max(np.abs(offset[r]-val[f'base_full{1+j}'].to_numpy()))
            assert gap<1e-7,(year,rep,r,gap)
            diffs[f'{rep}:{r}']=float(gap)
        result.append(evaluate(val,offset,cor,reps,singles,True,(conf.model,conf.strength)))
    return pd.concat(result),dict(year=year,source_training_pairs=len(src),excluded_query_overlap=len(set(src.pair_id)&blocked),base_replay_max_difference=diffs,all_unordered_queries_excluded=len(blocked),feature_sha256=sha(args.features/f'features_{year}.csv.gz'))

def main():
    p=argparse.ArgumentParser()
    for name in ['source','candidate-dir','features','out']:p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    inputs=['scope','source_year','target_year','input_rep']+ID+['full_rank','single_rank','shortlisted','base_full1','base_full2']
    qs={y:pd.read_csv(args.candidate_dir/f'candidates_{y}.csv.gz',usecols=inputs) for y in [2022,2023]}
    blocked=set.union(*[set(x.pair_id) for x in qs.values()])
    scored=[];checks=[]
    for y in [2022,2023]:
        res,ck=train_year(y,args,qs,blocked)
        scored.append(res);checks.append(ck)
    cand=pd.concat(scored,ignore_index=True).sort_values(TASK+['anchor_id','rank_functional'])
    assert len(cand)==6287 and not cand.duplicated(TASK+['anchor_id','partner_id']).any()
    cand.to_csv(args.out/'candidate_scores.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    noms=cand[cand.rank_functional==1]
    assert len(noms)==1756 and not noms.duplicated(TASK+['anchor_id']).any()
    noms.to_csv(args.out/'nominations.csv',index=False)
    json_out={'source_receipts':checks,'scripts':{name:sha(Path(__file__).parent/name) for name in ['train.py','source_util.py','PROTOCOL.md','extract_dmso.py']},'outputs':{f.name:sha(f) for f in sorted(args.out.glob('*.csv*'))}}
    (args.out/'seal.json').write_text(json.dumps(json_out,indent=2)+'\n')
    print('Sealed',len(cand),len(noms),flush=True)
if __name__=='__main__':main()
