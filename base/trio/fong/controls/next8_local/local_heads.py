"""Swap-equivariant single-parent similarity for two physical supervision heads."""
import os
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
import sys,json,gc
from hashlib import sha256
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.spatial.distance import cdist,pdist
from sklearn.decomposition import PCA
OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
sys.path.insert(0,str(ROOT/'next7_debug'))
import factorized as fac
from factorized import KEY,CONDS,COLUMNS,RIDGES
MM=['D','P','add','joint']
NE={'D':'D','P':'P','add':'A','joint':'J'}

def scale(x,z):
    return (x-z.mean(0))/np.maximum(z.std(0),1e-8)
def weighted(x,tr):
    return x/max(float(np.mean(x.diagonal()[tr])),1e-8)
def local(rows,rna,tr):
    ia,ib=[rows[c].to_numpy(int) for c in ('rna_a','rna_b')]
    g=np.unique(np.r_[ia[tr],ib[tr]])
    orig=rna['X']
    cols=np.isfinite(orig[g]).any(axis=0)
    raw=orig[:,cols]
    xx=np.where(np.isfinite(raw),raw,np.nanmedian(raw[g],axis=0))
    pca=PCA(n_components=min(16,len(g)-1),svd_solver='full').fit(xx[g])
    pc=pca.transform(xx)
    pc=scale(pc,pc[g])
    kp=np.exp(-cdist(pc,pc,'sqeuclidean')/max(1e-8,np.median(pdist(pc[g],'sqeuclidean'))))
    gmean=kp[:,g].mean(1)
    kp=kp-gmean[:,None]-gmean[None,:]+gmean[g].mean()
    aa,bb,cc=(rows['Glc15_'+c].to_numpy() for c in ('a','b','ab'))
    def coords(a,b,d):
        return np.c_[a,b,d,d-(a+b)/2,abs(d-a),abs(d-b)]
    x1,x2=coords(aa,bb,cc),coords(bb,aa,cc)
    both=np.r_[x1[tr],x2[tr]]
    z1,z2=scale(x1,both),scale(x2,both)
    dwidth=max(1e-8,np.median(pdist(np.r_[z1[tr],z2[tr]],'sqeuclidean')))
    n=len(rows)
    # Accumulate the four assignments separately, with a sign only for odd pooling.
    old=fac.paired_kernel(rows,rna,tr)
    outputs={}
    for par in (0,1):
        kd,ke,ki=(np.zeros((n,n)) for i in range(3))
        for k,(left,idx) in enumerate(((z1,ia),(z2,ib))):
            for j,(right,jdx) in enumerate(((z1,ia),(z2,ib))):
                sign=-1 if par==0 and k!=j else 1
                gram=kp[np.ix_(idx,jdx)]
                kd+=sign*np.exp(-cdist(left,right,'sqeuclidean')/dwidth)
                ke+=sign*gram
                ki+=sign*gram*(left@right.T)
        d=.5*(weighted(kd,tr)+old[par]['D'])
        p=.5*(weighted(ke,tr)+old[par]['P'])
        a=.5*(d+p)
        joint=.5*(a+weighted(ki,tr))
        outputs[par]=dict(D=d,P=p,add=a,joint=joint)
    return outputs

def optimize(study):
    data,rna,_,(reference,alt)=fac.tables(study,ROOT/'next6_ddr')
    supervised=data.loc[data.ref.eq(reference)&data.fold.ge(2),KEY+['batch','fold']+COLUMNS]
    base=data.loc[data.ref.eq(reference),KEY+['batch','fold','Glc15_a','Glc15_b','Glc15_ab','rna_a','rna_b']]
    rec,choices=[],[]
    for src,tgt in fac.EXP[study][-1]:
        tab=base.loc[base.batch.eq(src)].merge(supervised,on=KEY+['batch','fold'],how='left',validate='one_to_one').sort_values(KEY).reset_index(drop=True)
        y=tab[COLUMNS].to_numpy()
        full=np.flatnonzero(tab.fold.ge(2))
        va=np.flatnonzero(tab.fold.eq(2))
        tr=np.flatnonzero(tab.fold.ge(3))
        te=np.flatnonzero(tab.fold.le(1))
        assert np.isfinite(y[full]).all() and np.isnan(y[te]).all()
        out=tab.iloc[te][KEY+['fold']].copy().assign(source=src,target=tgt)
        trial=local(tab.iloc[np.r_[tr,va]],rna,np.arange(len(tr)))
        best={}
        for par,maps in trial.items():
            jj=np.arange(par,4,2)
            for m,k in maps.items():
                path=fac.ridge_path(k,np.arange(len(tr)),np.arange(len(tr),len(tr)+len(va)),y[tr][:,jj],bool(par),RIDGES)
                mse=((path-y[va][:,jj,None])**2).mean(0)
                best[par,m]=np.argmin(mse,axis=1)
                for j,l in enumerate(best[par,m]):
                    choices.append(dict(study=study,source=src,axis=COLUMNS[jj[j]],model=m,ridge=RIDGES[l],val_mse=mse[j,l]))
        del trial,maps,k
        gc.collect()
        mats=local(tab,rna,full)
        for par,maps in mats.items():
            jj=np.arange(par,4,2)
            for m,k in maps.items():
                path=fac.ridge_path(k,full,te,y[full][:,jj],bool(par),RIDGES)
                for j,l in enumerate(best[par,m]):
                    out[m+'_'+COLUMNS[jj[j]]]=path[:,j,l]
        del mats,maps,k
        gc.collect()
        rec.append(out)
        print(study,src,flush=True)
    return pd.concat(rec).assign(study=study),pd.DataFrame(choices)

def fit():
    rec=[];config=[]
    for study in fac.EXP:
        r,c=optimize(study)
        rec.append(r);config.append(c)
    path=OUT/'predictions.csv.gz'
    pd.concat(rec).to_csv(path,index=False,compression={'method':'gzip','mtime':0})
    pd.concat(config).to_csv(OUT/'choices.csv',index=False)
    (OUT/'predictions.sha256').write_text(sha256(path.read_bytes()).hexdigest()+'\n')

def score():
    path=OUT/'predictions.csv.gz'
    assert sha256(path.read_bytes()).hexdigest()==(OUT/'predictions.sha256').read_text().strip()
    p=pd.read_csv(path)
    summary=[];led=[];export=[]
    for study,g in p.groupby('study'):
        old=pd.read_csv(ROOT/'next7_debug'/study/'per_pair.csv.gz')
        cols=KEY+['fold','source','target']
        h=g.merge(old,how='left',on=cols,suffixes=('','_prior'),validate='one_to_one')
        y=h[[e+'_closest' for e in CONDS]].to_numpy()
        assert np.isfinite(y).all()
        for mode in ['mid','both']:
            for m in MM:
                signs=[]
                for e in CONDS:
                    u=h[('additive' if mode=='mid' else m)+'_'+e+'_order']
                    v=h[m+'_'+e+'_midside']
                    s=np.sign(u*v)
                    h[f'{mode}_{m}_{e}']=s
                    signs.append(s)
                h[mode+'_'+m+'_correct']=(np.array(signs).T==y).all(1)
                export.append(h[cols+['study']].assign(model='local_'+mode+'_'+m,Gal15=signs[0],Anti15=signs[1]))
        scope=['all','agree_repeat','switch_repeat','stable_repeat','switch_strict','midpoint_repeat']
        controls=['old_selected','old_additive','old_PaD','additive','PaD']
        for m in controls:
            h[m+'_correct']=h[m+'_both'].astype(bool)
        h['all']=True
        for fold,hh in h.groupby('fold'):
            for source,ff in list(hh.groupby('source'))+[(0,hh)]:
                for flag in scope:
                    z=ff.loc[ff[flag]]
                    for m in controls+['mid_'+m for m in MM]+['both_'+m for m in MM]:
                        if fold==1 and m.startswith('old_'):
                            continue
                        cc=z[m+'_correct']
                        c2=z[('both_add' if m.startswith('both') else 'mid_add')+'_correct']
                        summary.append(dict(study=study,fold=fold,source=source,scope=flag,model=m,n=len(z),unique_pairs=len(z.drop_duplicates(KEY)),both=cc.sum(),fixes_vs_matched=(cc&~c2).sum(),harms_vs_matched=(~cc&c2).sum()))
        led.append(h[cols+['study']+scope+[e+'_closest' for e in CONDS]+[c for c in h if c.endswith('_correct')]+[c for c in h if c.startswith(('mid_','both_')) and not c.endswith('_correct')]])
    pd.concat(export).to_csv(OUT/'scores.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    pd.concat(led).to_csv(OUT/'pair_ledger.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    pd.DataFrame(summary).to_csv(OUT/'metrics.csv',index=False)
if __name__=='__main__':
    {'fit':fit,'score':score}[sys.argv[1]]()
