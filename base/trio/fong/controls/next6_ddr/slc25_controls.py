"""Fit strong same-fold controls for held K562 SLC25 gene pairs."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key] = '1'

from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

KEY = ['gene_a','gene_b']
CONDS = ['Gal15','Anti15']
SEED = 20261130


def digest(a,b):
    h = sha256(('slc25-v1|'+a+'|'+b).encode()).hexdigest()
    return int(h[:13], 16) % 5


def odd_map(a,b,z,train):
    """RBF feature map that negates under exchanging the two genes."""
    both=np.r_[a[train], b[train]]
    center=both.mean(axis=0)
    scale=np.maximum(both.std(axis=0),1e-8)
    a,b=(a-center)/scale,(b-center)/scale
    if z.shape[1]:
        z=(z-z[train].mean(axis=0))/np.maximum(z[train].std(axis=0),1e-8)
    x=np.c_[a,b,z]
    swap=np.c_[b,a,z]
    la=np.random.default_rng(SEED).choice(train,size=min(192,len(train)),replace=False)
    u=x[la];v=swap[la]
    sd=cdist(x,u,'sqeuclidean')
    bandwidth=max(1e-8,np.median(np.c_[sd[la],cdist(x[la],v,'sqeuclidean')]))
    k=np.exp(-sd/bandwidth)-np.exp(-cdist(swap,u,'sqeuclidean')/bandwidth)
    w,e=eigh((k[la]+k[la].T)/2,check_finite=False)
    ok=w>max(1e-10,1e-9*w[-1])
    return k@(e[:,ok]/np.sqrt(w[ok]))


def maps(tab, expr, train, batch):
    a=tab[f'Glc15_a_b{batch}'].to_numpy()
    b=tab[f'Glc15_b_b{batch}'].to_numpy()
    ab=tab[f'Glc15_ab_b{batch}'].to_numpy()
    # Weakness and nearest observed growth are both available to the functional kernel.
    f=odd_map(np.c_[a,abs(a-ab)],np.c_[b,abs(b-ab)],np.c_[ab,ab-a-b],train)
    ia=tab.rna_a.to_numpy(int);ib=tab.rna_b.to_numpy(int)
    seen=np.unique(np.r_[ia[train],ib[train]])
    values=expr['X']
    filled=np.where(np.isfinite(values),values,np.nan_to_num(np.nanmedian(values[seen],axis=0)))
    dim=min(16,len(seen)-1)
    reducer=PCA(n_components=dim,svd_solver='full').fit(filled[seen])
    pc=reducer.transform(filled)
    q=np.asarray(expr['gene_transcript_index'],dtype=int)
    pos=np.maximum(q,0)
    a_self=np.where(q[ia]>=0,filled[ia,pos[ia]],0)
    b_self=np.where(q[ib]>=0,filled[ib,pos[ib]],0)
    a_cross=np.where(q[ib]>=0,filled[ia,pos[ib]],0)
    b_cross=np.where(q[ia]>=0,filled[ib,pos[ia]],0)
    e=odd_map(np.c_[pc[ia],a_self,a_cross],np.c_[pc[ib],b_self,b_cross],np.empty((len(ia),0)),train)
    return f,e,{'weak_parent':np.sign(b-a),'closest_parent':np.sign(abs(ab-b)-abs(ab-a))}


def decision(f,y,train,test,c):
    use=train[y[train]!=0]
    lr=LogisticRegression(C=c,fit_intercept=False,max_iter=1000,solver='lbfgs')
    return lr.fit(f[use],y[use]).decision_function(f[test])


def cv(f,e,y,train,val,name):
    weight_grid=[.1,1.,10.] if name=='additive' else [0.]
    candidates=[]
    use=y[val]!=0
    for c,w in product([.01,.1,1.,10.,100.],weight_grid):
        x=features(f,e,name,w)
        p=decision(x,y,train,val,c)
        mse=np.mean(np.logaddexp(0,-p[use]*y[val][use]))
        candidates.append((mse,c,w,p))
    return min(candidates,key=lambda r:r[0])


def features(f,e,name,w):
    if name=='functional':
        return f
    if name=='expression':
        return e
    return np.c_[f,np.sqrt(w)*e]


def load(trip_path,expr_path):
    t=pd.read_csv(trip_path)
    t=t.loc[t['ref'].eq('pDNA') & t.n_a.ge(4) & t.n_b.ge(4) & t.n_ab.ge(4)]
    cols=KEY+[f'{d}_{k}' for d in ['Glc15']+CONDS for k in ('a','b','ab','order','midside','closest')]
    a=t.loc[t.batch.eq(1),cols]
    b=t.loc[t.batch.eq(2),cols]
    tab=a.merge(b,on=KEY,suffixes=('_b1','_b2'),validate='one_to_one')
    expr=np.load(expr_path,allow_pickle=False)
    idx={g:i for i,g in enumerate(expr['symbols'])}
    tab=tab.assign(rna_a=tab.gene_a.map(idx),rna_b=tab.gene_b.map(idx)).dropna().sort_values(KEY).reset_index(drop=True)
    tab['fold']=[digest(a,b) for a,b in tab[KEY].itertuples(index=False,name=None)]
    tab['agree']=(tab.Gal15_closest_b1==tab.Gal15_closest_b2)&(tab.Anti15_closest_b1==tab.Anti15_closest_b2)
    tab['switch']=tab.agree & (tab.Gal15_closest_b1!=tab.Anti15_closest_b1)
    tab['midpoint_switch']=tab.switch.copy()
    for batch in [1,2]:
        x=tab[f'Gal15_order_b{batch}'];y=tab[f'Anti15_order_b{batch}']
        w=tab[f'Gal15_midside_b{batch}'];z=tab[f'Anti15_midside_b{batch}']
        tab['midpoint_switch'] &= (np.sign(x)==np.sign(y)) & (np.sign(w)!=np.sign(z))
    return tab,expr


def fit(trip_path,expr_path,out):
    tab,expr=load(trip_path,expr_path)
    full_n=len(tab)
    tab=tab.loc[tab.fold.ne(0)].reset_index(drop=True)
    k=tab.fold.to_numpy()
    tr,val,refit,test=[np.flatnonzero(keep) for keep in [k>=3,k==2,k>=2,k==1]]
    results=[];preds=[];param=[]
    for batch in [1,2]:
        other=3-batch
        ytrain=tab[[f'{d}_closest_b{batch}' for d in CONDS]].to_numpy(int)
        ytest=tab[[f'{d}_closest_b{other}' for d in CONDS]].to_numpy(int)[test]
        f,e,fixed=maps(tab,expr,tr,batch)
        within={m:np.repeat(p[val,None],2,axis=1) for m,p in fixed.items()}
        tuned={}
        for name in ['functional','expression','additive']:
            p=[]
            for end,d in enumerate(CONDS):
                l,c,w,s=cv(f,e,ytrain[:,end],tr,val,name)
                tuned[name,end]=(c,w)
                param.append(dict(batch_input=batch,model=name,end=d,weight=w,C=c,validation_log_loss=l))
                p.append(np.sign(s))
            within[name]=np.array(p).T
        simple=max(['functional','weak_parent','closest_parent'],key=lambda name:(within[name]==ytrain[val]).all(axis=1).sum())
        f,e,fixed=maps(tab,expr,refit,batch)
        bank={m:np.repeat(p[test,None],2,axis=1) for m,p in fixed.items()}
        for name in ['functional','expression','additive']:
            p=[]
            for end in [0,1]:
                c,w=tuned[name,end]
                p.append(np.sign(decision(features(f,e,name,w),ytrain[:,end],refit,test,c)))
            bank[name]=np.array(p).T
        hold=tab.iloc[test][KEY+['switch','agree','midpoint_switch']].copy()
        hold['batch_input']=batch
        hold['chosen_simple']=simple
        agree=hold.agree.to_numpy()
        mid=hold.midpoint_switch.to_numpy()
        sw=hold.switch.to_numpy()
        st=agree & ~sw
        hold['target_Gal15']=ytest[:,0];hold['target_Anti15']=ytest[:,1]
        for model,p in bank.items():
            both=(p==ytest).all(axis=1)
            simple_ok=(bank[simple]==ytest).all(axis=1)
            results.append(dict(batch_input=batch,model=model,chosen_simple=model==simple,
                training_pairs=len(refit),test_pairs=len(hold),
                both_correct=both.sum(),rep_agree=agree.sum(),rep_agree_correct=(agree&both).sum(),
                true_switch=sw.sum(),true_switch_correct=(sw&both).sum(),
                midpoint_switch=mid.sum(),midpoint_switch_correct=(mid&both).sum(),
                stable=st.sum(),stable_correct=(st&both).sum(),
                repairs=(both&~simple_ok).sum(),losses=(~both&simple_ok).sum()))
            hold[model+'_Gal15']=p[:,0]
            hold[model+'_Anti15']=p[:,1]
        preds.append(hold)
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(results).to_csv(out/'controls_summary.csv',index=False)
    pd.concat(preds,ignore_index=True).to_csv(out/'controls_per_pair.csv',index=False)
    pd.DataFrame(param).to_csv(out/'controls_tuning.csv',index=False)
    (out/'controls_audit.json').write_text(json.dumps(dict(input_pairs=full_n,expression_genes=len(expr['symbols']),
         assessed_genes=len(set(tab.gene_a)|set(tab.gene_b)),reserve_without_model_scoring=full_n-len(tab),
         selection='held pair fold 1 and opposing biological batch',tested_PaD=False),indent=2))
    print(pd.DataFrame(results).to_string(index=False))


if __name__=='__main__':
    cmd=ArgumentParser()
    for name in ('triplets','expression','out'):
        cmd.add_argument(name,type=Path)
    a=cmd.parse_args()
    fit(a.triplets,a.expression,a.out)
