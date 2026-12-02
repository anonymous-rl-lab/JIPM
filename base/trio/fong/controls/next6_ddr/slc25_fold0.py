"""Exactly matched, sealed-label interaction test for the prespecified SLC25 reserve."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'

from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

from slc25_controls import KEY,CONDS,SEED,digest


C_GRID=[.01,.1,1.,10.,100.]
W_GRID=[.1,.5,.9]


def write_csv(tab,path):
    tab.to_csv(path,index=False)


def file_sha256(p):
    return sha256(p.read_bytes()).hexdigest()


def prepare(triplets,expression,out):
    out.mkdir(exist_ok=True,parents=True)
    t=pd.read_csv(triplets)
    t=t[t.n_a.ge(4)&t.n_b.ge(4)&t.n_ab.ge(4)]
    rna=np.load(expression,allow_pickle=False)
    idx={g:i for i,g in enumerate(rna['symbols'])}
    t=t[t.gene_a.isin(idx)&t.gene_b.isin(idx)].copy()
    t['fold']=[digest(a,b) for a,b in t[KEY].itertuples(index=False,name=None)]
    t['rna_a']=t.gene_a.map(idx)
    t['rna_b']=t.gene_b.map(idx)
    t=t.sort_values(['batch']+KEY)
    key=KEY+['batch','fold']
    fit=t.loc[t.ref.eq('pDNA') & t.fold.ne(1)]
    write_csv(fit[key+['rna_a','rna_b','Glc15_a','Glc15_b','Glc15_ab']],out/'fit_inputs.csv')
    ycols=[d+'_'+k for d,k in product(CONDS,['closest','order','midside'])]
    write_csv(fit.loc[fit.fold.ne(0),key+[d+'_closest' for d in CONDS]],out/'training_labels.csv')
    write_csv(t.loc[t.fold.eq(0),key+['ref']+ycols],out/'held_labels.csv')
    (out/'prepare.json').write_text(json.dumps(dict(
        original= file_sha256(triplets),
        expression=file_sha256(expression),
        hashes={name:file_sha256(out/name) for name in ('fit_inputs.csv','training_labels.csv','held_labels.csv')},
        expected_reserve_pairs=fit.loc[fit.fold.eq(0),KEY].drop_duplicates().shape[0]),indent=2)+'\n')


def scale_ab(a,b,z,train):
    mix=np.r_[a[train],b[train]]
    m=mix.mean(axis=0)
    sd=np.maximum(mix.std(axis=0),1e-8)
    a,b=(a-m)/sd,(b-m)/sd
    if z.shape[1]:
        z=(z-z[train].mean(axis=0))/np.maximum(z[train].std(axis=0),1e-8)
    return np.c_[a,b,z],np.c_[b,a,z]


def raw_rbf(a,b,z,train):
    x,s=scale_ab(a,b,z,train)
    q=cdist(x[train],np.r_[x[train],s[train]],'sqeuclidean')
    d=max(1e-8,np.median(q))
    return np.exp(-cdist(x,x,'sqeuclidean')/d),np.exp(-cdist(s,x,'sqeuclidean')/d)


def use_odd(k,r,train):
    s=(k-r)
    s=(s+s.T)/2
    return s/max(1e-10,s.diagonal()[train].mean())


def kernels(tab,expr,train):
    a,b,h=[tab[d].to_numpy() for d in ('Glc15_a','Glc15_b','Glc15_ab')]
    d0,d1=raw_rbf(np.c_[a,abs(a-h)],np.c_[b,abs(b-h)],np.c_[h,h-a-b],train)
    ia,ib=[tab[d].to_numpy(int) for d in ('rna_a','rna_b')]
    seen=np.unique(np.r_[ia[train],ib[train]])
    x=expr['X']
    # Retain all measured descriptors; impute only from expression targets in the fit.
    finite=np.isfinite(x[seen]).any(axis=0)
    x=x[:,finite]
    x=np.where(np.isfinite(x),x,np.nanmedian(x[seen],axis=0))
    pca=PCA(n_components=min(16,len(seen)-1),svd_solver='full').fit(x[seen])
    score=pca.transform(x)
    idx=expr['gene_transcript_index'].astype(int).copy()
    path=np.flatnonzero(finite)
    lookup={int(i):j for j,i in enumerate(path)}
    idx=np.array([lookup.get(i,-1) for i in idx])
    safe=np.maximum(idx,0)
    def direction(q,t):
        return np.where(idx[t]>=0,x[q,safe[t]],0)
    ea=np.c_[score[ia],direction(ia,ia),direction(ia,ib)]
    eb=np.c_[score[ib],direction(ib,ib),direction(ib,ia)]
    p0,p1=raw_rbf(ea,eb,np.empty((len(tab),0)),train)
    base={'D':use_odd(d0,d1,train),'P':use_odd(p0,p1,train),'J':use_odd(d0*p0,d1*p1,train)}
    return base,{'weak_parent':np.sign(b-a),'nearest_parent':np.sign(abs(h-b)-abs(h-a))}


def combine(k,m,w):
    if m in k:
        return k[m]
    additive=w*k['D']+(1-w)*k['P']
    if m=='additive':
        return additive
    return (additive+k['J'])/2


def feature(k,train,query):
    sub=k[np.ix_(train,train)]
    spectrum,directions=eigh(sub,check_finite=False)
    good=spectrum>max(1e-10,spectrum[-1]*1e-9)
    basis=directions[:,good]/np.sqrt(spectrum[good])
    return sub@basis,k[np.ix_(query,train)]@basis


def fit_binary(X, Y, Xq, C):
    use=Y!=0
    model=LogisticRegression(C=C,fit_intercept=False,solver='lbfgs',max_iter=1000)
    return model.fit(X[use],Y[use]).decision_function(Xq)


def select(k,train,val,y,method):
    positions=[]
    for weight in W_GRID if method in ['PaD','additive'] else [0.]:
        X, Xq=feature(combine(k,method,weight),train,val)
        for C in C_GRID:
            p=np.array([fit_binary(X,y[train,e],Xq,C) for e in (0,1)]).T
            valid=y[val]!=0
            loss=(np.logaddexp(0,-p*y[val])*valid).sum(axis=0)/valid.sum(axis=0)
            positions.append((loss,C,weight,p))
    choice=[min(positions,key=lambda v:v[0][i]) for i in (0,1)]
    params=[(c,w,float(loss[i])) for i,(loss,c,w,p) in enumerate(choice)]
    sign=np.array([p[:,i] for i,(loss,c,w,p) in enumerate(choice)]).T
    return params,sign


def fit(out,expr_path):
    # Test labels deliberately have no argument or path in this fit routine.
    meta=json.loads((out/'prepare.json').read_text())
    assert meta['expression']==file_sha256(expr_path)
    assert meta['hashes']['fit_inputs.csv']==file_sha256(out/'fit_inputs.csv')
    assert meta['hashes']['training_labels.csv']==file_sha256(out/'training_labels.csv')
    x=pd.read_csv(out/'fit_inputs.csv')
    labels=pd.read_csv(out/'training_labels.csv')
    assert not labels.fold.eq(0).any()
    expr=np.load(expr_path,allow_pickle=False)
    config={}
    preds=[]
    for b in (1,2):
        t=x[x.batch.eq(b)].merge(labels,on=KEY+['batch','fold'],how='left',validate='one_to_one')
        assert t.loc[t.fold.eq(0),[d+'_closest' for d in CONDS]].isna().all().all()
        cv1,cv2,refit,test=[np.flatnonzero(s) for s in (t.fold.ge(3),t.fold.eq(2),t.fold.ge(2),t.fold.eq(0))]
        y=t[[d+'_closest' for d in CONDS]].fillna(0).to_numpy(int)
        before,fd=kernels(t,expr,cv1)
        validation={k:np.repeat(v[cv2,None],2,axis=1) for k,v in fd.items()}
        end_cfg={}
        models=['D','P','J','additive','PaD']
        for m in models:
            end_cfg[m],v=select(before,cv1,cv2,y,m)
            validation[m]=np.sign(v)
        candidates=['D','P','nearest_parent','weak_parent']
        strongest=max(candidates,key=lambda name:(validation[name]==y[cv2]).all(axis=1).sum())
        after,fd=kernels(t,expr,refit)
        results=t.iloc[test][KEY].copy()
        results['batch_input']=b
        results['selected_single_source']=strongest
        for m in models+list(fd):
            for e,end in enumerate(CONDS):
                if m in fd:
                    p=fd[m][test]
                else:
                    C,w,_=end_cfg[m][e]
                    X,Xq=feature(combine(after,m,w),refit,test)
                    p=fit_binary(X,y[refit,e],Xq,C)
                results[f'{m}_{end}']=p
        config[str(b)]={'strongest':strongest,'methods':end_cfg,'refit':len(refit),'held':len(test)}
        preds.append(results)
    write_csv(pd.concat(preds,ignore_index=True),out/'locked_predictions.csv')
    config['prediction_sha256']=file_sha256(out/'locked_predictions.csv')
    (out/'prediction_lock.json').write_text(json.dumps(config,indent=2)+'\n')
    print(config['prediction_sha256'])


def score(out):
    pred=out/'locked_predictions.csv'
    receipt=json.loads((out/'prediction_lock.json').read_text())
    assert receipt['prediction_sha256']==file_sha256(pred)
    meta=json.loads((out/'prepare.json').read_text())
    assert meta['hashes']['held_labels.csv']==file_sha256(out/'held_labels.csv')
    p=pd.read_csv(pred)
    y=pd.read_csv(out/'held_labels.csv')
    pdf=y.loc[y.ref.eq('pDNA')].copy()
    pdf['batch_input']=3-pdf.batch
    z=p.merge(pdf,on=KEY+['batch_input'],validate='one_to_one')
    w=y.pivot(index=KEY,columns=['batch','ref'])
    def gather(end,stat,refs):
        return np.array([w[(end+'_'+stat,b,r)].to_numpy() for b,r in product((1,2),refs)])
    def audit(refs,suffix):
        a,b=[gather(d,'closest',refs) for d in CONDS]
        st=(a[0]!=0)&(b[0]!=0)&(a==a[0]).all(axis=0)&(b==b[0]).all(axis=0)
        sw=st&(a[0]!=b[0])
        order=np.sign(gather('Gal15','order',refs))==np.sign(gather('Anti15','order',refs))
        side=np.sign(gather('Gal15','midside',refs))!=np.sign(gather('Anti15','midside',refs))
        return {f'agree_{suffix}':st,f'switch_{suffix}':sw,f'midpoint_{suffix}':sw&order.all(axis=0)&side.all(axis=0)}
    sub=w.index.to_frame(index=False).assign(**audit(['pDNA'],'repeated'),**audit(['pDNA','d0'],'strict'))
    z=z.merge(sub,on=KEY,validate='many_to_one')
    for e in CONDS:
        z['selected_'+e]=z.apply(lambda row: row[row.selected_single_source+'_'+e],axis=1)
    models=['weak_parent','nearest_parent','D','P','J','selected','additive','PaD']
    y=z[[e+'_closest' for e in CONDS]].to_numpy()
    for model in models:
        v=np.sign(z[[model+'_'+e for e in CONDS]].to_numpy())
        z[model+'_correct']=(v==y).all(axis=1)
    outrows=[]
    masks={'all':np.ones(len(z),bool)}
    for suffix in ('repeated','strict'):
        for typ in ('agree','switch','midpoint'):
            masks[typ+'_'+suffix]=z[typ+'_'+suffix].to_numpy()
        masks['stable_'+suffix]=(z['agree_'+suffix]&~z['switch_'+suffix]).to_numpy()
    for ref,mask in masks.items():
        g=z.loc[mask]
        for b,r in g.groupby('batch_input'):
            for model in models:
                y=r[model+'_correct'].to_numpy()
                old=r.selected_correct.to_numpy()
                matched=r.additive_correct.to_numpy()
                outrows.append(dict(scope=ref,batch_input=b,model=model,n=len(r),correct=int(y.sum()),
                   repair_vs_single=int((y&~old).sum()),harm_vs_single=int((~y&old).sum()),
                   repair_vs_additive=int((y&~matched).sum()),harm_vs_additive=int((~y&matched).sum())))
    write_csv(pd.DataFrame(outrows),out/'metrics.csv')
    outrows=[]
    allgenes=np.unique(z[KEY].to_numpy())
    rng=np.random.default_rng(SEED)
    for ref,mask in masks.items():
        g=z.loc[mask]
        for b in ('both',1,2):
            r=g if b=='both' else g[g.batch_input.eq(b)]
            a1,a2=[np.searchsorted(allgenes,r[k]) for k in KEY]
            counts=rng.multinomial(len(allgenes),np.full(len(allgenes),1/len(allgenes)),size=1000)
            weights=counts[:,a1]*counts[:,a2]
            norm=weights.sum(axis=1)
            for comp in ['selected','additive','J']:
                gains=r.PaD_correct.to_numpy(int)-r[comp+'_correct'].to_numpy(int)
                dist=100*(weights[norm>0]@gains)/norm[norm>0]
                lo,hi=np.quantile(dist,[.025,.975]) if len(dist) else (np.nan,np.nan)
                outrows.append(dict(scope=ref, batch=b, comparator=comp, nb=len(gains),
                           gain_pp=100*gains.mean() if len(gains) else np.nan, lo=lo,hi=hi))
    write_csv(pd.DataFrame(outrows),out/'paired_gene_bootstrap.csv')
    write_csv(z,out/'per_pair.csv')
    print(pd.read_csv(out/'metrics.csv').query("model in ['selected','additive','PaD','J']").to_string(index=False))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('task',choices=['prepare','fit','score'])
    p.add_argument('out',type=Path)
    p.add_argument('--triplets',type=Path)
    p.add_argument('--expr',type=Path)
    a=p.parse_args()
    if a.task=='prepare':
        prepare(a.triplets,a.expr,a.out)
    elif a.task=='fit':
        fit(a.out,a.expr)
    else:
        score(a.out)
