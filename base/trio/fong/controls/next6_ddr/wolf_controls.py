"""Existing matched-kernel control classes in a new three-replicate HCT116 assay."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
import pandas as pd

from slc25_fold0 import CONDS,KEY,combine,feature,fit_binary,kernels,select,file_sha256
from wolf_measure import combine as combine_repeat


def fold(a,b):
    return int(sha256(('wolf-orion-v1|'+a+'|'+b).encode()).hexdigest()[:13],16)%5


def once(triplet,expr_path,out):
    e=np.load(expr_path,allow_pickle=False)
    idx={a:i for i,a in enumerate(e['symbols'])}
    all_t=pd.read_csv(triplet)
    ok=all_t.n_ab.ge(4)&all_t.n_a.ge(4)&all_t.n_b.ge(4)
    q=all_t.loc[ok].copy()
    q=q[q.gene_a.isin(idx)&q.gene_b.isin(idx)]
    main, sub=combine_repeat(q,('w1',),(1,2,3))
    strict, st=combine_repeat(q,('w1','input'),(1,2,3))
    mask_cols=['both_agree','true_switch','midpoint_only','parent_only']
    tags=sub[KEY+mask_cols].merge(st[KEY+mask_cols],on=KEY,suffixes=('_rep','_strict'))
    t=q.loc[q.ref.eq('w1')].merge(tags,on=KEY,validate='many_to_one')
    t=t.sort_values(['batch']+KEY)
    t['fold']=[fold(a,b) for a,b in t[KEY].itertuples(index=False,name=None)]
    n_total=t[KEY].drop_duplicates().shape[0]
    n_reserve=t.loc[t.fold.eq(0),KEY].drop_duplicates().shape[0]
    t=t.loc[t.fold.ne(0)].copy()
    t['rna_a']=t.gene_a.map(idx)
    t['rna_b']=t.gene_b.map(idx)
    preds=[]
    fits={}
    for source,target in [(1,2),(2,3),(3,1)]:
        x=t[t.batch.eq(source)].reset_index(drop=True)
        cv1,cv2,refit,test=[np.flatnonzero(v) for v in (x.fold.ge(3),x.fold.eq(2),x.fold.ge(2),x.fold.eq(1))]
        y=x[[d+'_closest' for d in CONDS]].to_numpy(int)
        before,det=kernels(x,e,cv1)
        models=['D','P','additive']
        cfg={}
        vpred={k:np.repeat(a[cv2,None],2,axis=1) for k,a in det.items()}
        for model in models:
            cfg[model],score=select(before,cv1,cv2,y,model)
            vpred[model]=np.sign(score)
        selected=max(['D','P','nearest_parent','weak_parent'],key=lambda m:(vpred[m]==y[cv2]).all(axis=1).sum())
        after,det=kernels(x,e,refit)
        result=x.iloc[test][KEY+[j for j in tags.columns if j not in KEY]].copy()
        result['batch_input']=source
        result['batch_target']=target
        result['selected']=selected
        for model in models+list(det):
            for i,d in enumerate(CONDS):
                if model in det:
                    p=det[model][test]
                else:
                    c,w,_=cfg[model][i]
                    k=combine(after,model,w)
                    a,a0=feature(k,refit,test)
                    p=fit_binary(a,y[refit,i],a0,c)
                result[model+'_'+d]=p
        fits[str(source)]=dict(model=cfg,selected=selected,train=len(refit))
        yy=t[t.batch.eq(target)][KEY+[d+'_closest' for d in CONDS]]
        preds.append(result.merge(yy,on=KEY,validate='one_to_one'))
    bank=pd.concat(preds,ignore_index=True)
    out.mkdir(exist_ok=True,parents=True)
    (out/'fit_audit.json').write_text(json.dumps(dict(n_pairs=n_total,n_reserve=n_reserve,expression=file_sha256(expr_path),
           phenotype=file_sha256(triplet),fits=fits,n_primary_audited=main,n_strict_audited=strict,PaD_fitted=False),indent=2)+'\n')
    report=[]
    for (scope,mask) in [('all',pd.Series(True,index=bank.index))] + [(s,bank[s]) for s in tags if s not in KEY]:
        for source,g in bank[mask].groupby('batch_input'):
            gi=g.copy()
            yt=g[[d+'_closest' for d in CONDS]].to_numpy()
            selected=g['selected'].iloc[0]
            base=(np.sign(g[[selected+'_'+d for d in CONDS]].to_numpy())==yt).all(axis=1)
            for name in ['weak_parent','nearest_parent','D','P','additive']:
                p=np.sign(g[[name+'_'+d for d in CONDS]].to_numpy())
                good=(p==yt).all(axis=1)
                report.append(dict(scope=scope,source_batch=source,target_batch=g.batch_target.iloc[0],
                                   model=name,preselected_baseline=name==selected,n=len(g),both_correct=good.sum(),
                                   repairs_vs_preselected=(good&~base).sum(),losses_vs_preselected=(~good&base).sum()))
    bank.to_csv(out/'baseline_per_pair.csv',index=False)
    pd.DataFrame(report).to_csv(out/'baseline_metrics.csv',index=False)
    print(pd.DataFrame(report).query("model in ['D','P','additive'] and scope in ['all','both_agree_rep','true_switch_rep','true_switch_strict']").to_string(index=False))

if __name__=='__main__':
    p=ArgumentParser()
    for key in ['triplets','expression','out']:
        p.add_argument(key,type=Path)
    args=p.parse_args()
    once(args.triplets,args.expression,args.out)
