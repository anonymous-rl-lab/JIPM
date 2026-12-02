"""Refit only the already selected Fong specification, then serialize its numerical state."""
import argparse
import os
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS']:
    os.environ[key]='1'
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack,csr_matrix
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from predict import PAIR, EARLY, ENDS, early_table, parent_values, sparse_ids, continuous

ROOT=Path(__file__).resolve().parent


def lookup(x,genes,yt):
    single=x[:,:,:2].transpose(0,2,1).reshape(-1,3)
    outcomes=yt[:,:,:2].transpose(0,2,1).reshape(-1,2)
    df=pd.DataFrame(single,columns=EARLY)
    df['gene']=genes.ravel()
    df[ENDS]=outcomes
    keys=['gene',*EARLY]
    means=df.groupby(keys,sort=False)[ENDS].median().reset_index()
    reg=Ridge(alpha=1.).fit(means[EARLY],means[ENDS])
    med=df.groupby('gene')[ENDS].median()
    return {'signatures':means[keys+ENDS].values.tolist(),'by_gene':dict(zip(med.index,med.values.tolist())),
            'counts':df.gene.value_counts().to_dict(),'coefficient':reg.coef_.tolist(),'intercept':reg.intercept_.tolist()}


def index_meta(g,x,train):
    n=len(g)
    genes,idx=np.unique(g,return_inverse=True)
    idx=idx.reshape(n,2)
    ids,ct=np.unique(idx[train],return_counts=True)
    gs=np.concatenate([idx.reshape(-1,1),x[...,:2].transpose(0,3,1,2).reshape(n*2,-1)],1)
    codes,uni=pd.factorize(pd.MultiIndex.from_arrays(gs.T),sort=True)
    sigids,sigct=np.unique(codes.reshape(n,2)[train],return_counts=True)
    active_ids=[]
    for i in sigids[sigct>=3]:
        a=uni[i]
        active_ids.append([genes[int(a[0])],*a[1:],int(i)])
    return {'active_genes':[[genes[i],int(i)] for i in ids[ct>=3]],'gene_columns':len(genes),
            'active_signatures':active_ids,'signature_columns':len(uni)}


def fit_early(data,out):
    out.mkdir(exist_ok=True,parents=True)
    f,x=early_table(data/'early.csv.gz')
    g=f[PAIR].to_numpy()
    fold=f.merge(pd.read_csv(data/'folds.csv'),on=PAIR,validate='one_to_one').fold.to_numpy()
    train=np.flatnonzero(fold>=2)
    ydf=pd.read_csv(data/'late_train.csv.gz').sort_values(PAIR+['batch'])
    assert f.iloc[train].reset_index(drop=True).equals(ydf.drop_duplicates(PAIR)[PAIR].reset_index(drop=True))
    late_cols=[e+'_'+s for e in ENDS for s in ['a','b','ab']]
    y=ydf[late_cols].to_numpy().reshape(len(train),2,2,3)
    meta=index_meta(g,x,train)
    g=g[train];x=x[train]
    n=len(x)
    pp=np.zeros((n,2,2,2));counts=np.zeros((n,2,2))
    meta['parents']=[]
    for j in range(2):
        for base,hold in KFold(5,shuffle=True,random_state=1031).split(x):
            state=lookup(x[base,j],g[base],y[base,j])
            pp[hold,j],counts[hold,j]=parent_values(g[hold],x[hold,j],state)
        meta['parents'].append(lookup(x[:,j],g,y[:,j]))
    pair,guide=sparse_ids(g,x,meta)
    feat=[];means=[];scales=[]
    for j in range(2):
        z=continuous(x,pp,counts,j)
        scale=StandardScaler().fit(z)
        feat.append(hstack([csr_matrix(np.clip(scale.transform(z),-7.,7.)),pair,guide],format='csr'))
        means.append(scale.mean_);scales.append(scale.scale_)
    avg=sum(feat)/2.
    yt=y[:,:,:,2]-pp.mean(3)
    def ridge(x,y):
        return Ridge(alpha=5.,solver='lsqr',max_iter=1200,tol=2.e-6).fit(x,y)
    common=ridge(avg,yt.mean(1))
    offsets=[ridge(hstack([feat[j]-avg,feat[j]*.35],format='csr'),yt[:,j]-yt.mean(1)) for j in range(2)]
    meta.update(model='vr_decomp_main_5',alpha=5,training_pairs=len(train),target_batches=[1,2],
                condition_endpoints={'Gal15':'MCF7 day 9','Anti15':'MDA-MB-231 day 9'})
    (out/'index.json').write_text(json.dumps(meta,ensure_ascii=False,separators=(',',':'))+'\n')
    np.savez_compressed(out/'coefficients.npz',means=means,scales=scales,common_coef=common.coef_,
                        common_intercept=common.intercept_,offset_coef=[m.coef_ for m in offsets],
                        offset_intercept=[m.intercept_ for m in offsets])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('training_data',type=Path)
    p.add_argument('--out',type=Path,default=ROOT)
    a=p.parse_args();fit_early(a.training_data,a.out)
