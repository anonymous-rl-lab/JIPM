from pathlib import Path
import sys,os
for n in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[n]='1'
import numpy as np
import pandas as pd
from hashlib import sha256
from sklearn.decomposition import PCA
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'next8_main'))
from fit import path,scaled,PENALTIES,COLUMNS,CONDS,EXP,KEY,tables

EXTRA={'k562':'Pyr15','hct116':'Hyp15'}
def designs(rows,rna,tr,ends):
    ga,gb=rows.rna_a.to_numpy(int),rows.rna_b.to_numpy(int)
    seen=np.unique(np.r_[ga[tr],gb[tr]])
    ia,ib=[(v[:,None]==seen).astype(float) for v in (ga,gb)]
    xx=rna['X'].astype(float)
    xx=xx[:,np.isfinite(xx[seen]).any(0)]
    xx=np.where(np.isfinite(xx),xx,np.nanmedian(np.where(np.isfinite(xx[seen]),xx[seen],np.nan),axis=0))
    pc=PCA(svd_solver='full',n_components=min(8,len(seen)-1)).fit(xx[seen])
    rf=pc.transform(xx)/np.sqrt(np.maximum(pc.explained_variance_,1e-8))
    ra,rb=rf[ga],rf[gb]
    p=np.c_[(ra+rb)/2,ra*rb,abs(ra-rb)]
    p=scaled(p,tr)/np.sqrt(p.shape[1])
    D=[];J=[];raw=[];u=[];m={}
    for e in ends:
        a,b,ab=rows[[e+'_'+c for c in ['a','b','ab']]].to_numpy().T
        mid=(a+b)/2-ab
        m[e]=mid
        d=np.c_[(a+b)/2,abs(a-b),ab,mid,ab-a-b]
        knots=np.quantile(d[tr],[.25,.5,.75],axis=0)
        D.append(np.column_stack([d]+[np.maximum(d-k,0) for k in knots]))
        raw.append(d)
        sd=max(np.std(np.r_[a[tr],b[tr]]),1.e-8)
        mu=np.mean(np.r_[a[tr],b[tr]])
        u.append((b-a)/sd)
        J.append(np.column_stack((ra*((b-mu)/sd)[:,None]+rb*((a-mu)/sd)[:,None],(ra+rb)*scaled(mid[:,None],tr))))
    d=np.column_stack(D);d=scaled(d,tr)/np.sqrt(d.shape[1])
    j=np.column_stack(J);j=scaled(j,tr)/np.sqrt(j.shape[1])
    raw=np.column_stack(raw);raw=scaled(raw,tr)/np.sqrt(raw.shape[1])
    idmain=ia+ib
    odd=np.column_stack([*u,ib-ia])
    return odd,{'aff':raw,'D':np.c_[d,idmain],'P':np.c_[p,idmain],'add':np.c_[d,idmain,p],'J':np.c_[d,idmain,p,j]},m

def fit(study):
    q,rna,src,refs=tables(study,ROOT/'next6_ddr')
    extra=EXTRA[study]
    inputs=KEY+['fold','batch','rna_a','rna_b']+[e+'_'+c for e in ['Glc15',extra] for c in ['a','b','ab']]
    q=q[q.ref.eq(refs[0])]
    labs=q.loc[q.fold.ge(2),KEY+['batch']+COLUMNS]
    assert np.isfinite(q[inputs[6:]].to_numpy()).all()
    scores=[];rec=[]
    for s,t in EXP[study][-1]:
        rows=q.loc[q.batch.eq(s),inputs].merge(labs,on=KEY+['batch'],how='left',validate='one_to_one')
        y=rows[COLUMNS].to_numpy()
        mask=rows.fold.to_numpy()
        assert not np.isfinite(y[mask<2]).any()
        for nm,endset in [('glc',['Glc15']),('two',['Glc15',extra])]:
            tuned={};chosen=None
            for fitround in [False,True]:
                tr,te=(np.flatnonzero(mask>=2),np.flatnonzero(mask<2)) if fitround else (np.flatnonzero(mask>=3),np.flatnonzero(mask==2))
                odd,mid,m=designs(rows,rna,tr,endset)
                vals={}
                for model,x in [('order',odd),*mid.items()]:
                    true=y[:,::2] if model=='order' else y[:,1::2]
                    z=path(x,true,tr,te,model!='order')
                    if not fitround:
                        errs=np.mean((z-true[te,:,None])**2,axis=0)
                        tuned[model]=errs.argmin(1)
                        for e,k in zip(CONDS,tuned[model]):
                            rec.append(dict(study=study,source=s,inputs=nm,m=model,endpoint=e,alpha=PENALTIES[k],choice=''))
                    vals[model]=z[:,np.arange(2),tuned[model]]
                for en,value in m.items():
                    for ss in [-1,1]:
                        vals[en+str(ss)]=np.repeat((value[te]*ss)[:,None],2,axis=1)
                u=vals.pop('order')
                signs={k:np.sign(u*v) for k,v in vals.items()}
                if not fitround:
                    cand=[k for k in vals if k not in ['add','J']]
                    truth=np.sign(y[te,::2]*y[te,1::2])
                    hit=np.stack([signs[k]==truth for k in cand],axis=0)
                    all_win=np.argmax(hit.all(2).sum(1))
                    j0,j1=hit.sum(1).argmax(0)
                    if (hit[j0,:,0]&hit[j1,:,1]).sum()>hit[all_win].all(1).sum():
                        chosen=[cand[j0],cand[j1]]
                    else:
                        chosen=[cand[all_win]]*2
                    for e,rule in zip(CONDS,chosen):
                        rec.append(dict(study=study,source=s,inputs=nm,m='simple',endpoint=e,alpha=None,choice=rule))
                else:
                    vals['simple']=np.column_stack([vals[rule][:,j] for j,rule in enumerate(chosen)])
                    for model,z in vals.items():
                        out=rows.iloc[te][KEY+['fold']].copy()
                        out['model']=nm+'_'+model
                        out['study']=study
                        out['source']=s
                        out['target']=t
                        for j,e in enumerate(CONDS):
                            out[e]=u[:,j]*z[:,j]
                            out[e+'_order']=u[:,j]
                            out[e+'_midpoint']=z[:,j]
                        scores.append(out)
    return pd.concat(scores),pd.DataFrame(rec)

def trainall():
    results=[fit(s) for s in EXP]
    p=HERE/'scores.csv.gz'
    pd.concat([x for x,_ in results]).to_csv(p,index=False,compression={'method':'gzip','mtime':0})
    pd.concat([y for _,y in results]).to_csv(HERE/'selection.csv',index=False)
    (HERE/'scores.sha256').write_text(sha256(p.read_bytes()).hexdigest())
def score():
    p=HERE/'scores.csv.gz'
    assert sha256(p.read_bytes()).hexdigest()==(HERE/'scores.sha256').read_text()
    allpred=pd.read_csv(p)
    out=[]; led=[]
    for s in EXP:
        g=allpred[allpred.study.eq(s)]
        keys=KEY+['source','target','fold']
        old=pd.read_csv(ROOT/'next7_debug'/s/'per_pair.csv.gz')
        flags=['switch_repeat','switch_strict','stable_repeat','agree_repeat','midpoint_repeat']
        truth=g.merge(old[keys+flags+['old_selected_both','old_additive_both','old_PaD_both']+[e+'_closest' for e in CONDS]],on=keys,validate='many_to_one')
        truth['both']=np.logical_and.reduce([np.sign(truth[e])==truth[e+'_closest'] for e in CONDS])
        truth['all']=True
        piv=truth.pivot(index=keys,columns='model',values='both').rename_axis(columns=None)
        truth=truth.merge(piv[['two_add','two_simple','glc_J']],on=keys,validate='many_to_one')
        for (fold,model),d in truth.groupby(['fold','model']):
            for flag in ['all']+flags:
                z=d[d[flag]]
                for ref in ['two_add','two_simple','glc_J']:
                    a=z[ref]; b=z.both
                    out.append(dict(study=s,fold=fold,model=model,scope=flag,reference=ref,n=len(z),both=b.sum(),fixed=(b&~a).sum(),broken=(a&~b).sum()))
        led.append(truth)
    z=pd.DataFrame(out)
    z.to_csv(HERE/'metrics.csv',index=False)
    pd.concat(led).to_csv(HERE/'ledger.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    print(z[z.reference.eq('two_add')&z.model.isin(['glc_J','two_simple','two_D','two_add','two_J'])].pivot(index=['study','fold','model'],columns='scope',values='both').to_string())
if __name__=='__main__':
    {'fit':trainall,'score':score}[sys.argv[1]]()
