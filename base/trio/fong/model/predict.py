"""Run the fixed Fong two-culture parental assignment from early measurements only."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack

PAIR = ['gene_a', 'gene_b']
EARLY = ['Glc15', 'Gal3', 'Anti3']
ENDS = ['Gal15', 'Anti15']
ROOT = Path(__file__).resolve().parent
COLS = [f'{condition}_{kind}' for condition in EARLY for kind in ('a', 'b', 'ab')]


def early_table(path):
    frame = pd.read_csv(path, usecols=PAIR+['batch']+COLS, dtype={gene:str for gene in PAIR}, keep_default_na=False)
    if frame.empty or frame[PAIR].eq('').any().any() or (frame.gene_a >= frame.gene_b).any():
        raise ValueError('Supply nonempty ordered distinct parent symbols with gene_a < gene_b.')
    frame = frame.sort_values(PAIR+['batch']).reset_index(drop=True)
    batches = frame.groupby(PAIR,sort=False).batch.agg(tuple)
    if not batches.map(lambda values:values==(1,2)).all():
        raise ValueError('Each pair needs exactly one early record in each of batches 1 and 2.')
    x = frame[COLS].to_numpy(float).reshape(-1,2,3,3)
    if not np.isfinite(x).all():
        raise ValueError('All nine normalized early measurements in each batch must be finite.')
    return frame.drop_duplicates(PAIR)[PAIR].reset_index(drop=True), x


def make_design(x, parents, counts):
    a,b = x[:,:,0],x[:,:,1]
    comparable = counts.max(1)+1 <= 3*(counts.min(1)+1)
    flip = np.where(comparable,
        parents[:,:,1].mean(1)+1.e-8*b.mean(1) < parents[:,:,0].mean(1)+1.e-8*a.mean(1),
        counts[:,1]>counts[:,0])
    av,bv = np.where(flip[:,None],b,a),np.where(flip[:,None],a,b)
    ap,bp = np.where(flip[:,None],parents[:,:,1],parents[:,:,0]),np.where(flip[:,None],parents[:,:,0],parents[:,:,1])
    double=x[:,:,2]
    z=np.c_[av,bv,double,(av+bv)/2-double,np.abs(av-bv),ap,bp,
            np.min(parents,2),np.max(parents,2),np.log1p(np.sort(counts,axis=1))]
    return z,flip


def continuous(x, parents, counts, j):
    n=len(x)
    other=[1-j]
    z,flip=make_design(x[:,j],parents[:,j],counts[:,j])
    def ordered(v):
        return np.where(flip[:,None,None],v[...,::-1],v).reshape(n,-1)
    remote=x[:,other].mean(1)
    deviation=x[:,:,:,:2].mean(3)-x[:,:,:,2]
    transport=parents-x[:,:,1:,:2]
    expanded=np.c_[ordered(remote[:,:,:2]),remote[:,:,2],deviation[:,other].mean(1),
                   ordered(parents[:,other].mean(1)),ordered(transport[:,other].mean(1))]
    return np.c_[z,expanded]


def parent_values(gene,x,lookup):
    by_sig={(row[0],*row[1:4]):row[4:] for row in lookup['signatures']}
    by_gene=lookup['by_gene']
    counts=lookup['counts']
    n=len(gene)
    sigs=x[:,:,:2].transpose(0,2,1).reshape(-1,3)
    symbols=gene.ravel()
    p=sigs@np.asarray(lookup['coefficient']).T+np.asarray(lookup['intercept'])
    for i,(g,sig) in enumerate(zip(symbols,sigs)):
        v=by_sig.get((g,*sig),by_gene.get(g))
        if v is not None:
            p[i]=v
    cnt=np.array([counts.get(g,0) for g in symbols]).reshape(n,2)
    return p.reshape(n,2,2).transpose(0,2,1),cnt


def sparse_ids(gene,x,meta):
    n=len(gene)
    index={g:i for g,i in meta['active_genes']}
    gids={(row[0],*row[1:-1]):row[-1] for row in meta['active_signatures']}
    signatures=x[...,:2].transpose(0,3,1,2).reshape(n,2,-1)
    def columns(mapping,keys,width):
        out=[]
        for j in range(2):
            ix=np.array([mapping.get(key,-1) for key in keys(j)],dtype=int)
            r=np.flatnonzero(ix>=0)
            out.append(csr_matrix((np.ones(len(r)),(r,ix[r])),shape=(n,width)))
        return out[0]+out[1]
    pair=columns(index,lambda j:gene[:,j],meta['gene_columns'])
    guide=columns(gids,lambda j:((g,*v) for g,v in zip(gene[:,j],signatures[:,j])),meta['signature_columns'])
    return pair, guide*.5


def predict(frame,x,meta,state):
    n=len(x)
    g=frame[PAIR].to_numpy()
    parents=np.zeros((n,2,2,2))
    counts=np.zeros((n,2,2))
    for j,lookup in enumerate(meta['parents']):
        parents[:,j],counts[:,j]=parent_values(g,x[:,j],lookup)
    pair,guide=sparse_ids(g,x,meta)
    features=[]
    for j in range(2):
        z=continuous(x,parents,counts,j)
        z=np.clip((z-state['means'][j])/state['scales'][j],-7,7)
        features.append(hstack([csr_matrix(z),pair,guide],format='csr'))
    avg=sum(features)/2.
    common=avg@state['common_coef'].T+state['common_intercept']
    result=[]
    for j in range(2):
        d=hstack([features[j]-avg,features[j]*.35],format='csr')
        offset=d@state['offset_coef'][j].T+state['offset_intercept'][j]
        pp=parents[:,j]
        midpoint=pp.mean(2)
        ab=midpoint+(common+offset)
        scores=(pp[:,:,1]-pp[:,:,0])*(midpoint-ab)
        df=frame.assign(source=2-j,target=j+1)
        df[ENDS]=scores
        for e in ENDS:
            df[e+'_parent']=np.where(df[e]>0,df.gene_a,np.where(df[e]<0,df.gene_b,'tie'))
        result.append(df)
    return pd.concat(result,ignore_index=True).sort_values(PAIR+['source'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('early',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--state-dir',type=Path,default=ROOT)
    args=p.parse_args()
    f,x=early_table(args.early)
    meta=json.loads((args.state_dir/'index.json').read_text())
    with np.load(args.state_dir/'coefficients.npz',allow_pickle=False) as state:
        y=predict(f,x,meta,state)
    y.to_csv(args.output,index=False)


if __name__=='__main__':
    main()
