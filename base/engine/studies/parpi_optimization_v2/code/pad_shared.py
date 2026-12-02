"""Integrated shared-response PaD candidate: guide-matched D, B, low rank, J.

All fitting statistics and target normalization use fit indices only. The
scientific core is identical to the successful development smoke, and both
rank-zero and rank-two endpoints are checked against that smoke before freeze.
"""
from pathlib import Path
import gc,json,pickle,sys,time
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

VENDOR=Path(__file__).resolve().parent/'vendor'
sys.path.insert(0,str(VENDOR))
from atr_core import FeatureBank,nystrom,natural_features
from run_kernel import components_subset
from lowrank_model import prepare_background,fit_design_lowrank,predict_design_lowrank

def apply_matched(rows,matched_path,rep,mode='guide'):
    rows=rows.copy()
    with np.load(matched_path,allow_pickle=False) as z:
        ix=pd.Index(z['row_id']).get_indexer(rows.row_id);assert (ix>=0).all()
        for name in ['pair_id','hgnc_a','hgnc_b','group']:
            assert np.array_equal(rows[name].astype(str).to_numpy(),z[name][ix].astype(str)),name
        names=list(z['feature_names'])
        for suffix in ['ut_a','ut_b','drug_a','drug_b','ut_ab']:
            rows[f'rep{rep}_{suffix}']=z['X'][ix,names.index(mode+'_'+suffix)]
    return rows

def make_background_state(rows,fit,rep,context=True):
    fit=np.asarray(fit,int)
    ids=np.asarray(sorted(set(rows.iloc[fit].hgnc_a)|set(rows.iloc[fit].hgnc_b)))
    d=natural_features(rows,rep);mu=d[fit].mean(0);sd=np.maximum(d[fit].std(0),1e-8)
    pa=rows[f'rep{rep}_drug_a'].to_numpy(float);pb=rows[f'rep{rep}_drug_b'].to_numpy(float)
    pm=np.r_[pa[fit],pb[fit]].mean();ps=max(np.r_[pa[fit],pb[fit]].std(),1e-8)
    return {'gene_ids':ids,'Dmean':mu,'Dstd':sd,'partner_mean':float(pm),'partner_std':float(ps),
            'input_rep':int(rep),'context':bool(context)}

def gene_indices(rows,state):
    lookup={str(g):i for i,g in enumerate(state['gene_ids'])}
    a=rows.hgnc_a.map(lookup).fillna(-1).to_numpy(int)
    b=rows.hgnc_b.map(lookup).fillna(-1).to_numpy(int)
    return a,b

def background_design(rows,state):
    rep=int(state['input_rep']);ids=state['gene_ids'];n=len(ids)
    a,b=gene_indices(rows,state);ma=a>=0;mb=b>=0
    d=(natural_features(rows,rep)-state['Dmean'])/state['Dstd']
    context=bool(state['context']);dim=1+n+10+(2*n if context else 0)
    design=np.zeros((len(rows),dim),float);design[:,0]=1.
    ix=np.arange(len(rows));design[ix[ma],1+a[ma]]+=1.;design[ix[mb],1+b[mb]]+=1.
    design[:,1+n:1+n+10]=d
    if context:
        pos=1+n+10
        design[ix[ma],pos+a[ma]]=d[ma,9];design[ix[mb],pos+b[mb]]=d[mb,9]
        pa=rows[f'rep{rep}_drug_a'].to_numpy(float);pb=rows[f'rep{rep}_drug_b'].to_numpy(float)
        pos+=n
        design[ix[ma],pos+a[ma]]=(pb[ma]-state['partner_mean'])/state['partner_std']
        design[ix[mb],pos+b[mb]]=(pa[mb]-state['partner_mean'])/state['partner_std']
    return design,a,b

def penalty_vector(state,gene_lambda,kernel_rank,kernel_alpha=.1):
    n=len(state['gene_ids']);context=bool(state['context'])
    parts=[np.array([0.]),np.full(n,gene_lambda),np.full(10,1e-4*gene_lambda)]
    if context:parts.append(np.full(2*n,10*gene_lambda))
    if kernel_rank:parts.append(np.full(kernel_rank,kernel_alpha))
    return np.concatenate(parts)

def combine_kernel(ks,family):
    if family=='J':return ks['J']
    if family=='D':return ks['D']
    if family=='additive':return .5*ks['E']+.5*ks['D']
    if family=='PaD_mix':return .125*ks['E']+.125*ks['D']+.75*ks['J']
    raise ValueError(family)

def build_basis(data,rows,fit,rep,seed,family='J',m=1536):
    bank=FeatureBank(data,rows,fit,rep,seed=seed,max_landmarks=m)
    ks,pars=components_subset(bank,64,.1,1.,m,np.asarray(fit,int))
    local=pd.Index(fit).get_indexer(bank.land[:m]);assert (local>=0).all()
    K=combine_kernel(ks,family);del ks;gc.collect()
    F,whitener,num=nystrom(K,local);del K;gc.collect()
    return bank,F,whitener,pars,num

def fit_with_basis(rows,y,fit,bank,F,whitener,pars,*,gene_lambda=3.,rank=2,
                   factor_lambda=1.,family='J',context=True,seed=20281128):
    start=time.perf_counter();fit=np.asarray(fit,int)
    assert fit.ndim==1 and len(np.unique(fit))==len(fit) and len(fit)>0
    assert fit.min()>=0 and fit.max()<len(rows) and np.isfinite(np.asarray(y)[fit]).all()
    assert rows.row_id.is_unique and rows.pair_id.is_unique and (rows.hgnc_a!=rows.hgnc_b).all()
    assert len({tuple(sorted((str(a),str(b)))) for a,b in zip(rows.hgnc_a,rows.hgnc_b)})==len(rows),'Duplicated unordered gene pair'
    state=make_background_state(rows,fit,bank.rep,context=context)
    B,a,b=background_design(rows.iloc[fit],state);assert (a>=0).all() and (b>=0).all()
    base_dim=B.shape[1]
    if F is not None:design=np.c_[B,F]
    else:design=B
    del B;gc.collect()
    nr=0 if F is None else F.shape[1]
    penalty=penalty_vector(state,gene_lambda,nr)
    prepared=prepare_background(design,penalty)
    learned=fit_design_lowrank(a,b,np.asarray(y)[fit],design,penalty,n_genes=len(state['gene_ids']),
        rank=rank,lambda_factor=factor_lambda,loss_mode='directed',initialization='spectral',
        seed=20261128,maxiter=800,prepared_background=prepared)
    diag=learned['diagnostics']
    assert diag['success'],diag
    for name in ['final_objective','train_mse','gradient_inf_norm','background_stationarity_inf_norm']:
        assert np.isfinite(diag[name]),(name,diag)
    assert diag['gradient_inf_norm']<1e-3 and diag['background_stationarity_inf_norm']<1e-5,diag
    direct=predict_design_lowrank(learned,a,b,design)
    weight=learned['background_weights'];scale=learned['target_scale']
    model={**state,'U':learned['U'],'V':learned['V'],'target_scale':scale,'target_center':learned['target_center'],
           'background_weights':weight[:base_dim]*scale,'kernel_beta':np.zeros(0) if F is None else (whitener@weight[base_dim:])*scale,
           'landmark_indices':np.array([],int) if F is None else bank.land.copy(),
           'kernel_family':'none' if F is None else family,'kernel_pars':pars,
           'config':{'gene_lambda':gene_lambda,'rank':rank,'factor_lambda':factor_lambda,'context':context,'kernel_family':'none' if F is None else family,
                     'kernel_alpha':.1,'context_penalty_ratio':10.,'D_penalty_ratio':1e-4,'we':.1,'wd':1.,'pca':64,'m':len(bank.land),
                     'landmark_seed':seed,'initialization':'spectral','optimizer_seed':20261128,'loss_mode':'directed','maxiter':800},
           'fit_indices':fit.copy(),'diagnostics':learned['diagnostics']}
    assert np.isfinite(direct).all()
    del design,prepared;gc.collect()
    replay=predict(model,rows.iloc[fit],bank,fit)
    err=float(np.max(abs(direct-replay)))
    if err>1e-8:raise AssertionError(('Collapsed inference differs from trained predictor',err))
    model['diagnostics']['collapsed_prediction_max_abs']=err
    model['diagnostics']['integrated_seconds']=time.perf_counter()-start
    model['diagnostics']['cold_rule']='Unseen gene ID/background and free latent corrections are zero; functional background and continuous E,D kernel remain active.'
    return model

def kernel_prediction(model,bank,indices,swap=False,chunk=1024):
    if not len(model['kernel_beta']):return np.zeros(len(indices))
    p=model['kernel_pars'];E,Es=bank.E(64);D,Ds=bank.d,bank.ds
    li=model['landmark_indices'];El=E[li];Dl=D[li]
    if swap:E,Es=Es,E;D,Ds=Ds,D
    out=np.empty(len(indices))
    for start in range(0,len(indices),chunk):
        ix=np.asarray(indices[start:start+chunk],int)
        ec=np.exp(-.1*(cdist(E[ix],El,'sqeuclidean')/p['E_distance_median']).astype(np.float32))
        es=np.exp(-.1*(cdist(Es[ix],El,'sqeuclidean')/p['E_distance_median']).astype(np.float32))
        dc=np.exp(-(cdist(D[ix],Dl,'sqeuclidean')/p['D_distance_median']).astype(np.float32))
        ds=np.exp(-(cdist(Ds[ix],Dl,'sqeuclidean')/p['D_distance_median']).astype(np.float32))
        ks={'E':.5*(ec+es)/p['E_norm'],'D':.5*(dc+ds)/p['D_norm'],'J':.5*(ec*dc+es*ds)/p['J_norm']}
        out[start:start+len(ix)]=combine_kernel(ks,model['kernel_family']).astype(float)@model['kernel_beta']
    return out

def predict(model,query_rows,bank,indices,swap_kernel=False):
    expected=bank.rows.iloc[np.asarray(indices,int)]
    assert np.array_equal(query_rows.row_id.to_numpy(),expected.row_id.to_numpy()),'Query indices misaligned'
    for name,other in [('hgnc_a','hgnc_b'),('hgnc_b','hgnc_a')]:
        assert np.array_equal(query_rows[name].to_numpy(),expected[other if swap_kernel else name].to_numpy()),'Query gene identity misaligned'
    B,a,b=background_design(query_rows,model)
    p=B@model['background_weights']+model['target_center'];del B
    both=(a>=0)&(b>=0)
    if model['U'].shape[0] and both.any():
        u,v=model['U'],model['V'];aa=a[both];bb=b[both]
        p[both]+=.5*model['target_scale']*(np.sum(u[:,aa]*v[:,bb],axis=0)+np.sum(u[:,bb]*v[:,aa],axis=0))
    p+=kernel_prediction(model,bank,np.asarray(indices,int),swap=swap_kernel)
    return p

def swap_rows(rows,rep):
    z=rows.copy()
    for a,b in [('hgnc_a','hgnc_b'),('gene_a','gene_b'),(f'rep{rep}_ut_a',f'rep{rep}_ut_b'),(f'rep{rep}_drug_a',f'rep{rep}_drug_b')]:
        if a in z and b in z:z[a],z[b]=rows[b].to_numpy(),rows[a].to_numpy()
    return z

def save_model(prefix,model,bank):
    prefix=Path(prefix);prefix.parent.mkdir(parents=True,exist_ok=True)
    arrays={k:v for k,v in model.items() if k not in ['kernel_pars','config','diagnostics']}
    np.savez_compressed(str(prefix)+'.npz',**arrays)
    meta={k:model[k] for k in ['kernel_pars','config','diagnostics']}
    Path(str(prefix)+'.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    state_path=prefix.parent/'preprocessing.pkl'
    encoded=pickle.dumps(bank.state,protocol=5)
    if state_path.exists():assert state_path.read_bytes()==encoded,'Existing preprocessing belongs to another fit'
    else:state_path.write_bytes(encoded)

def load_model(prefix):
    prefix=Path(prefix)
    with np.load(str(prefix)+'.npz',allow_pickle=False) as z:d={k:z[k].copy() for k in z.files}
    d.update(json.loads(Path(str(prefix)+'.json').read_text()))
    for key in ['partner_mean','partner_std','target_scale','target_center']:d[key]=float(d[key])
    d['input_rep']=int(d['input_rep']);d['context']=bool(d['context']);d['kernel_family']=str(d['kernel_family'])
    return d
