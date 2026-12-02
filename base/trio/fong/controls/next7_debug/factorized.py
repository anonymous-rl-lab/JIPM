"""Fit measured order and midpoint separately using the locked PaD kernel family."""
import os
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'next6_ddr'))
from slc25_fold0 import KEY, CONDS, raw_rbf, use_odd, combine
from slc25_controls import digest
from wolf_controls import fold as wolf_fold

COLUMNS = [f'{end}_{part}' for end in CONDS for part in ('order','midside')]
RIDGES = np.array([.01,.1,1,10,100])
WEIGHTS = [.1,.5,.9]
METHODS = ['D','P','additive','PaD']
EXP = {
    'k562': ('slc25_results','slc25_results/replogle_slc25.npz','pDNA','d0',digest,[(1,2),(2,1)]),
    'hct116': ('wolf_results','wolf_recipient/recipient_expression.npz','w1','input',wolf_fold,[(1,2),(2,3),(3,1)]),
}


def hash_file(path):
    return sha256(path.read_bytes()).hexdigest()


def even_kernel(k_same,k_swap,train):
    out=k_same+k_swap
    out=(out+out.T)/2
    return out/max(1e-10,float(out.diagonal()[train].mean()))


def paired_kernel(rows,expr,train):
    """Same raw profiles and bandwidths as PaD, with explicit even and odd channels."""
    da,db,ab=[rows[f'Glc15_{c}'].to_numpy() for c in ('a','b','ab')]
    d0,d1=raw_rbf(np.c_[da,abs(da-ab)],np.c_[db,abs(db-ab)],np.c_[ab,ab-da-db],train)
    ia,ib=[rows[c].to_numpy(int) for c in ('rna_a','rna_b')]
    seen=np.unique(np.r_[ia[train],ib[train]])
    full=expr['X']
    finite=np.isfinite(full[seen]).any(axis=0)
    x=full[:,finite]
    x=np.where(np.isfinite(x),x,np.nanmedian(x[seen],axis=0))
    pos=PCA(n_components=min(16,len(seen)-1),svd_solver='full').fit(x[seen]).transform(x)
    lookup={int(old):new for new,old in enumerate(np.flatnonzero(finite))}
    ti=np.array([lookup.get(k,-1) for k in expr['gene_transcript_index'].astype(int)])
    ix=np.maximum(ti,0)
    def entry(q,t):
        return np.where(ti[t]>=0,x[q,ix[t]],0)
    a=np.c_[pos[ia],entry(ia,ia),entry(ia,ib)]
    b=np.c_[pos[ib],entry(ib,ib),entry(ib,ia)]
    p0,p1=raw_rbf(a,b,np.empty((len(rows),0)),train)
    maps={'D':(d0,d1),'P':(p0,p1),'J':(d0*p0,d1*p1)}
    return [{k:fun(a,b,train) for k,(a,b) in maps.items()} for fun in (use_odd,even_kernel)]


def ridge_path(matrix,fit,query,labels,even,alphas):
    """Use one decomposition for all candidates; center even models only."""
    k=matrix[np.ix_(fit,fit)]
    q=matrix[np.ix_(query,fit)]
    if even:
        m=k.mean(0)
        g=m.mean()
        k=k-m[None,:]-m[:,None]+g
        q=q-q.mean(1,keepdims=True)-m[None,:]+g
        center=labels.mean(0)
    else:
        center=np.zeros(labels.shape[1])
    eig,v=eigh((k+k.T)/2,check_finite=False)
    if eig[0]<-1e-5:
        raise ValueError(f'Non-PD kernel, smallest eigenvalue {eig[0]}')
    z=v.T@(labels-center)
    out=(q@v)@(z[:,:,None]/(np.maximum(eig,0)[:,None,None]+alphas[None,None,:])).reshape(len(eig),-1)
    return out.reshape(len(query),len(center),len(alphas))+center[None,:,None]


def tables(study,root):
    sub,e,primary,alternative,hash_fold,_=EXP[study]
    origin=root/sub/'triplets.csv.gz'
    expr_path=root/e
    rna=np.load(expr_path,allow_pickle=False)
    table=pd.read_csv(origin)
    ids={g:i for i,g in enumerate(rna['symbols'])}
    q=table.loc[table.n_a.ge(4)&table.n_b.ge(4)&table.n_ab.ge(4)&table.gene_a.isin(ids)&table.gene_b.isin(ids)].copy()
    q['fold']=[hash_fold(a,b) for a,b in q[KEY].itertuples(index=False,name=None)]
    q['rna_a']=q.gene_a.map(ids)
    q['rna_b']=q.gene_b.map(ids)
    return q, rna, (origin,expr_path), (primary,alternative)


def train_all(study,root,out):
    q,rna,sources,refs=tables(study,root)
    primary,_=refs
    # Retain fit covariates for all queries, but form the supervised table only from folds 2–4.
    covars=KEY+['batch','fold','rna_a','rna_b','Glc15_a','Glc15_b','Glc15_ab']
    base=q.loc[q.ref.eq(primary),covars]
    targets=q.loc[q.ref.eq(primary)&q.fold.ge(2),KEY+['batch','fold']+COLUMNS]
    assert not targets.fold.isin([0,1]).any()
    bank,choices=[],[]
    for source,target in EXP[study][-1]:
        rows=base.loc[base.batch.eq(source)].sort_values(KEY,kind='stable').merge(
            targets,on=KEY+['batch','fold'],how='left',validate='one_to_one')
        tr,va,f,te=[np.flatnonzero(mask) for mask in (rows.fold.ge(3),rows.fold.eq(2),rows.fold.ge(2),rows.fold.isin([0,1]))]
        assert rows.iloc[te][COLUMNS].isna().all().all()
        y=rows[COLUMNS].to_numpy()
        assert np.isfinite(y[f]).all()
        val=paired_kernel(rows.iloc[np.r_[tr,va]].reset_index(drop=True),rna,np.arange(len(tr)))
        tr_v=np.arange(len(tr))
        va_v=np.arange(len(tr),len(tr)+len(va))
        result=rows.iloc[te][KEY+['fold']].copy()
        result['source']=source
        result['target']=target
        final=paired_kernel(rows,rna,f)
        for model in METHODS:
            for parity in (0,1):
                jj=np.arange(parity,4,2)
                best=[None]*len(jj)
                for w in WEIGHTS if model in ('additive','PaD') else [0.]:
                    z=ridge_path(combine(val[parity],model,w),tr_v,va_v,y[tr][:,jj],bool(parity),RIDGES)
                    loss=((z-y[va][:,jj,None])**2).mean(0)
                    for j in range(len(jj)):
                        c=int(np.argmin(loss[j]))
                        config=(loss[j,c],w,RIDGES[c])
                        if best[j] is None or config<best[j]:
                            best[j]=config
                for i,(loss,w,alpha) in enumerate(best):
                    name=COLUMNS[jj[i]]
                    pred=ridge_path(combine(final[parity],model,w),f,te,y[f][:,[jj[i]]],bool(parity),np.array([alpha]))[:,0,0]
                    result[model+'_'+name]=pred
                    choices.append(dict(study=study,source=source,model=model,target=name,alpha=alpha,weight=w,val_mse=loss))
        bank.append(result)
        print(f'{study} {source}->{target}: {len(f)} fit; {len(te)} locked queries',flush=True)
    out.mkdir(parents=True,exist_ok=True)
    path=out/'locked_predictions.csv'
    pd.concat(bank,ignore_index=True).to_csv(path,index=False)
    pd.DataFrame(choices).to_csv(out/'choices.csv',index=False)
    (out/'lock.json').write_text(json.dumps({
        'inputs':[dict(name=p.name,sha256=hash_file(p)) for p in sources],
        'saved_prediction_sha256':hash_file(path),
        'fit_folds':[2,3,4], 'query_folds':[0,1], 'reference_exists_in_targets_fit':False},indent=2)+'\n')


def characterize(q,refs):
    columns=KEY+COLUMNS+[end+'_closest' for end in CONDS]
    primary,alternate=refs
    main=q.loc[q.ref.eq(primary),columns+['batch']]
    ycols=[end+'_closest' for end in CONDS]
    taglist=[]
    for group in [[primary],[primary,alternate]]:
        wide=q.loc[q.ref.isin(group),columns+['batch','ref']].pivot(index=KEY,columns=['ref','batch'])
        def get(field):
            return wide[field].to_numpy()
        one,two=(get(c) for c in ycols)
        consistent=(one[:,[0]]==one).all(1)&(two[:,[0]]==two).all(1)&(one[:,0]!=0)&(two[:,0]!=0)
        changed=consistent&(one[:,0]!=two[:,0])
        u=np.sign(get(COLUMNS[0]))==np.sign(get(COLUMNS[2]))
        v=np.sign(get(COLUMNS[1]))!=np.sign(get(COLUMNS[3]))
        suffix='repeat' if len(group)==1 else 'strict'
        taglist.append(wide.index.to_frame(index=False).assign(**{
            'agree_'+suffix:consistent,'switch_'+suffix:changed,
            'midpoint_'+suffix:changed&u.all(1)&v.all(1),
            'stable_'+suffix:consistent&~changed}))
    all_tags=taglist[0].merge(taglist[1],on=KEY,how='outer',validate='one_to_one')
    return main.merge(all_tags,on=KEY,validate='many_to_one')


def score(study,root,out):
    p=out/'locked_predictions.csv'
    assert hash_file(p)==json.loads((out/'lock.json').read_text())['saved_prediction_sha256']
    q,_,_,refs=tables(study,root)
    truth=characterize(q,refs).rename(columns={'batch':'target'})
    d=pd.read_csv(p).merge(truth,on=KEY+['target'],validate='many_to_one')
    flags=['agree_repeat','switch_repeat','midpoint_repeat','stable_repeat','agree_strict','switch_strict','midpoint_strict']
    for flag in flags:
        d[flag]=d[flag].fillna(False).astype(bool)
    y=d[[end+'_closest' for end in CONDS]].to_numpy()
    data=['old_selected','old_additive','old_PaD']
    sources='slc25_fold0' if study=='k562' else 'wolf_reserve'
    c=['source_batch','target_batch'] if study=='hct116' else ['batch_input','batch']
    f=pd.read_csv(root/sources/'per_pair.csv')
    f=f[KEY+c+[m+'_'+end for end in CONDS for m in ['selected','additive','PaD']]].rename(columns={
        c[0]:'source',c[1]:'target',**{m+'_'+end:'old_'+m+'_'+end for end in CONDS for m in ['selected','additive','PaD']}})
    d=d.merge(f,on=KEY+['source','target'],how='left',validate='one_to_one')
    assert d.loc[d.fold.eq(0),'old_PaD_Gal15'].notna().all()
    assert d.loc[d.fold.eq(1),'old_PaD_Gal15'].isna().all()
    for m in METHODS:
        x=d[[m+'_'+c for c in COLUMNS]].to_numpy()
        for i,end in enumerate(CONDS):
            d[m+'_'+end]=np.sign(x[:,i*2])*np.sign(x[:,i*2+1])
            d[m+'_trueorder_'+end]=np.sign(d[end+'_order'])*np.sign(x[:,i*2+1])
            d[m+'_truemid_'+end]=np.sign(d[end+'_midside'])*np.sign(x[:,i*2])
    for m in METHODS+data+[m+'_'+oracle for m in ('additive','PaD') for oracle in ('trueorder','truemid')]:
        pred=d[[m+'_'+e for e in CONDS]].to_numpy()
        d[m+'_both']=(np.sign(pred)==y).all(1)
        d[m+'_calls_switch']=np.sign(pred[:,0])!=np.sign(pred[:,1])
    counts,parts=[],[]
    flag_list=['all']+flags
    d['all']=True
    for (fold,src),g in d.groupby(['fold','source']):
        for s in flag_list:
            t=g.loc[g[s]]
            for m in METHODS+(data if fold==0 else [])+[m+'_'+oracle for m in ('additive','PaD') for oracle in ('trueorder','truemid')]:
                valid=len(t)
                b=t[m+'_both']
                matched=t['additive_both']
                counts.append(dict(study=study,fold=fold,source=src,scope=s,model=m,n=valid,both=int(b.sum()),
                    calls_switch=int(t[m+'_calls_switch'].sum()),paired_fixed_additive=int((b&~matched).sum()),
                    paired_broken_additive=int((~b&matched).sum())))
            for m in METHODS:
                for c in COLUMNS:
                    u=(np.sign(t[c])==np.sign(t[m+'_'+c]))
                    dx=t[m+'_'+c]-t[c]
                    parts.append(dict(study=study,fold=fold,source=src,scope=s,model=m,axis=c,n=len(t),
                        sign_correct=int(u.sum()),mse=float((dx*dx).mean())))
    d.to_csv(out/'per_pair.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    pd.DataFrame(counts).to_csv(out/'direction_metrics.csv',index=False)
    pd.DataFrame(parts).to_csv(out/'factor_metrics.csv',index=False)
    print(pd.DataFrame(counts).query("fold==0 and scope in ['all','switch_repeat'] and model in ['old_additive','old_PaD','additive','PaD']").to_string(index=False))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('mode',choices=['fit','score'])
    p.add_argument('study',choices=EXP)
    p.add_argument('sources',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    (train_all if a.mode=='fit' else score)(a.study,a.sources,a.out)
