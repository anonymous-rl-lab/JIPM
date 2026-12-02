"""Generic held-pair adapter for the frozen HCT week-three model; no scoring in fit."""
from __future__ import annotations

import os
for env in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[env]='1'

import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


BASE=Path(__file__).resolve().parents[1]
KEY=['gene_a','gene_b']
ROW=KEY+['batch']
ENDS=['Gal15','Anti15']
EARLY=['Glc15','Gal3','Anti3']
PARTS=['a','b','ab']
XC=[e+'_'+v for e in EARLY for v in PARTS]
YC=[e+'_'+v for e in ENDS for v in PARTS]
YC_GRAPH=[e+'_'+v for e in ENDS for v in ['a','b','order','midside']]
PHYS=[e+'_'+v for e in ENDS for v in ['order','midside']]

def import_source(alias,path):
    spec=importlib.util.spec_from_file_location(alias,BASE/path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

fix=import_source('frozen_midpoint','next8_week3/repair/run_repair.py')
early=import_source('frozen_early_baselines','next8_extra/run.py')

def sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()

def derive_labels(y):
    y=y.copy()
    for e in ENDS:
        if e+'_order' not in y:
            y[e+'_order']=y[e+'_b']-y[e+'_a']
        if e+'_midside' not in y:
            y[e+'_midside']=(y[e+'_a']+y[e+'_b'])/2-y[e+'_ab']
    return y

def signs(phys):
    return np.sign(phys[:,::2]*phys[:,1::2])

def simple_bank(t,v,rna,config=None,contexts=EARLY):
    """Apply the existing early-condition single and independent-source models only."""
    n=len(t)
    z=pd.concat([t,v],ignore_index=True)
    tr=np.arange(n);te=np.arange(n,len(z))
    odd,x,direct=early.designs(z,rna,tr,contexts)
    truth=z[PHYS].to_numpy()
    pred={};inds={}
    for name in (['order','aff','D','P','add'] if contexts==EARLY else ['order','D']):
        source=odd if name=='order' else x[name]
        response=truth[:,::2] if name=='order' else truth[:,1::2]
        bank=early.path(source,response,tr,te,name!='order')
        if config is None:
            idx=np.mean((bank-response[te,:,None])**2,axis=0).argmin(1)
        else:
            idx=config[name]
        inds[name]=idx
        pred[name]=bank[:,np.arange(2),idx]
    order=pred.pop('order')
    if contexts!=EARLY:
        return {'static_D':order*pred['D']},inds
    mids=np.column_stack([direct[e][te] for e in EARLY[1:]])
    copy_order=np.column_stack([(z[e+'_b']-z[e+'_a']).to_numpy()[te] for e in EARLY[1:]])
    result={'early_'+m:order*v for m,v in pred.items()}
    result.update(early_copy=copy_order*mids,early_graph_copy=order*mids)
    return result,inds

def pick_simple(bank,actual):
    names=['early_copy','early_graph_copy','early_aff','early_D','early_P']
    hit=np.stack([np.sign(bank[m])==actual for m in names])
    shared=hit.all(2).sum(1).argmax()
    i,j=hit.sum(1).argmax(0)
    if (hit[i,:,0]&hit[j,:,1]).sum()>hit[shared].all(1).sum():
        return [names[i],names[j]]
    return [names[shared]]*2

def fixed_pair(choices,bank):
    return np.column_stack([bank[m][:,i] for i,m in enumerate(choices)])

def choose_two(a,b,bank,truth):
    count=lambda m:(np.sign(bank[m])==truth).all(1).sum()
    return b if count(b)>count(a) else a

def repair_grids(t,q,rna,bag,choice,arms):
    """Create predictions only for requested arms; never produce A or C scores at gate."""
    n=len(t); both=pd.concat([t,q],ignore_index=True)
    midpoint=np.column_stack([bag[e][choice[e]][1] for e in ENDS])
    order=np.column_stack([bag[e][choice[e]][0][n:] for e in ENDS])
    resid=t[[e+'_midside' for e in ENDS]].to_numpy()-midpoint[:n]
    target=np.column_stack((resid.mean(1),(resid[:,0]-resid[:,1])/2))
    features=fix.designs(both,rna,n,midpoint)
    grids={m:fix.evaluate_grid(features[m],target,n) for m in arms}
    return order,midpoint[n:],grids

def one(d,rna,query_fold,stage):
    """Keep the second holdout absent from both training and querying."""
    tr,va,ft,h=[d.loc[mask].copy() for mask in (d.fold.ge(3),d.fold.eq(2),d.fold.ge(2),d.fold.eq(query_fold))]
    if not min(len(tr),len(va),len(h)):
        raise ValueError('empty training, validation or test group')
    assert h[YC_GRAPH].isna().all().all()
    assert np.isfinite(ft[YC_GRAPH].to_numpy()).all()
    actual=signs(va[PHYS].to_numpy())
    arms=['B'] if stage=='screen' else ['A','B','C']
    before=fix.pa.base(tr,va)
    b_choice=fix.pa.choose_base(d,before,tr,va)
    order,offset,grid=repair_grids(tr,va,rna,before,b_choice,arms)
    config={m:fix.select(order,offset,g,va) for m,g in grid.items()}
    simple_simple,sp=simple_bank(tr,va,rna)
    simple_choices=pick_simple(simple_simple,actual)
    simple_simple['early_simple']=fixed_pair(simple_choices,simple_simple)
    simple_simple['graph']=order*offset
    eorder=va[['Gal3_b','Anti3_b']].to_numpy()-va[['Gal3_a','Anti3_a']].to_numpy()
    simple_simple['early_order_graph_mid']=eorder*offset
    sm,sp0=simple_bank(tr,va,rna,contexts=['Glc15'])
    simple_simple.update(sm)
    i,j=config['B']
    simple_simple['fix_B']=order*fix.apply(offset,grid['B'],i,j)
    candidates=['graph','early_copy','static_D','early_D','early_graph_copy','early_order_graph_mid','early_aff','early_P','early_simple']
    s=max(candidates,key=lambda m:np.logical_and(np.sign(simple_simple[m])==actual,actual!=0).all(1).sum())
    a=choose_two('early_add','fix_B',simple_simple,actual)
    after=fix.pa.base(ft,h)
    order,offset,grid=repair_grids(ft,h,rna,after,b_choice,arms)
    pred,_=simple_bank(ft,h,rna,sp)
    pred['graph']=order*offset
    pred['early_order_graph_mid']=(h[['Gal3_b','Anti3_b']].to_numpy()-h[['Gal3_a','Anti3_a']].to_numpy())*offset
    sm,_=simple_bank(ft,h,rna,sp0,['Glc15'])
    pred.update(sm)
    for m,ij in config.items():
        pred['fix_'+m]=order*fix.apply(offset,grid[m],*ij)
    pred['early_simple']=fixed_pair(simple_choices,pred)
    pred['strongest_simple']=pred[s]
    pred['strongest_additive']=pred[a]
    choices=dict(graph=b_choice,penalty={k:list(map(int,v)) for k,v in sp.items()},
                 repair={k:list(map(int,v)) for k,v in config.items()},static_penalty={k:list(map(int,v)) for k,v in sp0.items()},simple=s,
                 early_simple=simple_choices,additive=a,fit_inner=len(tr),validation=len(va),refit=len(ft))
    return h,pred,choices

def check_keys(frame,keys):
    if frame.duplicated(keys).any() or frame[keys].isna().any().any():
        raise ValueError('non-unique or missing input keys')
    if not frame.gene_a.lt(frame.gene_b).all():
        raise ValueError('non-canonical gene pair')

def predict(x,truth_train,folds,rna,cycles,study,stage,query_fold):
    check_keys(x,ROW);check_keys(folds,KEY);check_keys(truth_train,ROW)
    bank=np.asarray(rna['X'])
    if bank.ndim!=2 or bank.shape[0]!=len(rna['symbols']) or len(set(rna['symbols']))!=len(rna['symbols']):
        raise ValueError('malformed expression matrix')
    ids={g:i for i,g in enumerate(rna['symbols'])}
    d=x[ROW+XC].merge(folds[KEY+['fold']],on=KEY,how='inner',validate='many_to_one')
    if not d.fold.isin(range(5)).all() or not np.isfinite(d[XC].to_numpy()).all():
        raise ValueError('invalid folds or missing phenotype input')
    for side in 'ab':
        d['rna_'+side]=d['gene_'+side].map(ids)
        if d['rna_'+side].isna().any():
            raise ValueError('missing RNA at prediction')
        d['rna_'+side]=d['rna_'+side].astype(int)
    lab=derive_labels(truth_train)
    lk=lab[ROW].merge(folds[KEY+['fold']],on=KEY,validate='many_to_one',how='left')
    if not lk.fold.isin([2,3,4]).all():
        raise ValueError('non-training late records were presented to prediction')
    d=d.merge(lab[ROW+YC_GRAPH],on=ROW,how='left',validate='one_to_one')
    p=[];logs=[]
    for source,target in cycles:
        if source==target:
            raise ValueError('source and outcome must be different recorded replicates')
        sd=d.loc[d.batch.eq(source)].sort_values(KEY)
        known=sd[sd.fold.ge(2)]
        if known[['rna_a','rna_b']].stack().nunique()<2:
            raise ValueError('insufficient source training genes')
        h,scores,log=one(sd,rna,query_fold,stage)
        logs.append(dict(study=study,source=source,target=target,**log))
        for m,z in scores.items():
            v=h[KEY+['fold']].assign(study=study,source=source,target=target,model=m)
            for j,e in enumerate(ENDS): v[e]=z[:,j]
            p.append(v)
    return pd.concat(p,ignore_index=True),logs

def run(argv=None):
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=['screen','confirm'])
    ap.add_argument('data',type=Path);ap.add_argument('out',type=Path)
    ap.add_argument('--screen-receipt',type=Path)
    a=ap.parse_args(argv)
    files={k:a.data/v for k,v in dict(early='early.csv.gz',rna='rna.npz',folds='folds.csv',train='late_train.csv.gz',metadata='metadata.json').items()}
    hashes={k:sha(v) for k,v in files.items()}
    meta=json.loads(files['metadata'].read_text())
    if a.stage=='confirm':
        if not a.screen_receipt:raise ValueError('screen approval receipt required')
        receipt=json.loads(a.screen_receipt.read_text())
        if receipt['input_sha256']!=hashes or receipt['decision']!='pass' or receipt['study']!=meta['study']:
            raise ValueError('receipt incompatible with fixed input or gate not passed')
    p,log=predict(pd.read_csv(files['early']),pd.read_csv(files['train']),pd.read_csv(files['folds']),
                  np.load(files['rna'],allow_pickle=False),meta['cycles'],meta['study'],a.stage,1 if a.stage=='screen' else 0)
    a.out.mkdir(exist_ok=True,parents=True)
    f=a.out/(a.stage+'_predictions.csv.gz')
    p.to_csv(f,index=False,compression={'method':'gzip','mtime':0})
    (a.out/(a.stage+'_seal.json')).write_text(json.dumps(dict(study=meta['study'],stage=a.stage,input_sha256=hashes,prediction_sha256=sha(f),choices=log),indent=2)+'\n')
if __name__=='__main__': run()
