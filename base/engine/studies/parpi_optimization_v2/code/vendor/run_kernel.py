#!/usr/bin/env python3
"""Train sealed PARPi kernel/control models without reading any test target.

Original ATR kernel/preprocessing/solver functions are unchanged. Nyström
features are computed only for the selection or refit rows; query inference is
chunked in original landmark coordinates. This reduces peak memory without
changing the scientific model.
"""
from pathlib import Path
import argparse, gc, hashlib, json, os, pickle, sys, time
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from threadpoolctl import threadpool_limits
from atr_core import FeatureBank, ALPHAS, nystrom, ridge_path, fit_ridge, natural_features

ROOT=Path(__file__).resolve().parents[1]
CORE=Path(__file__).resolve().with_name('atr_core.py')
TEST_GROUPS=['primary_pair_test','strict_gene_test','bridge_secondary_only']

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):
    Path(p).parent.mkdir(parents=True,exist_ok=True)
    Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False,
        default=lambda z:z.item() if isinstance(z,np.generic) else z.tolist() if isinstance(z,np.ndarray) else str(z))+'\n')
def cfgkey(x):return (x['dev_mse'],-x['alpha'],json.dumps({k:v for k,v in x.items() if k!='dev_mse'},sort_keys=True))

def maps_for_rows(ks,indices,land):
    lookup={int(v):i for i,v in enumerate(indices)}
    local=np.array([lookup[int(x)] for x in land])
    return local

def components_subset(bank,k,we,wd,m,indices,chunk=1024):
    """Exact original components on requested rows, with bounded temporaries."""
    E,Es=bank.E(k);D,Ds=bank.d,bank.ds
    em=max(float(np.median(pdist(np.r_[E[bank.ref],Es[bank.ref]],'sqeuclidean'))),1e-8)
    dm=max(float(np.median(pdist(np.r_[D[bank.ref],Ds[bank.ref]],'sqeuclidean'))),1e-8)
    ed=(np.sum((E-Es)**2,axis=1)/em).astype(np.float32)
    dd=(np.sum((D-Ds)**2,axis=1)/dm).astype(np.float32)
    ex=np.exp(-we*ed[bank.fit_indices]);dx=np.exp(-wd*dd[bank.fit_indices])
    en=float(np.mean(.5*(1+ex)));dn=float(np.mean(.5*(1+dx)));jn=float(np.mean(.5*(1+ex*dx)))
    pars={'E_distance_median':em,'D_distance_median':dm,'E_norm':en,'D_norm':dn,'J_norm':jn}
    ks={key:np.empty((len(indices),m),np.float32) for key in ['E','D','J']}
    El=E[bank.land[:m]];Dl=D[bank.land[:m]]
    for start in range(0,len(indices),chunk):
        ix=indices[start:start+chunk];sl=slice(start,start+len(ix))
        ec=np.exp(-we*(cdist(E[ix],El,'sqeuclidean')/em).astype(np.float32))
        es=np.exp(-we*(cdist(Es[ix],El,'sqeuclidean')/em).astype(np.float32))
        dc=np.exp(-wd*(cdist(D[ix],Dl,'sqeuclidean')/dm).astype(np.float32))
        ds=np.exp(-wd*(cdist(Ds[ix],Dl,'sqeuclidean')/dm).astype(np.float32))
        ks['E'][sl]=.5*(ec+es)/en;ks['D'][sl]=.5*(dc+ds)/dn;ks['J'][sl]=.5*(ec*dc+es*ds)/jn
    return ks,pars

def mixed(ks,cfg,indices):
    if cfg['family']=='joint':return ks['J'][indices]
    t,rho=cfg['t'],cfg['rho']
    return (1-rho)*(t*ks['E'][indices]+(1-t)*ks['D'][indices])+rho*ks['J'][indices]

def fit_compact(ks,pars,bank,cfg,y,fit):
    """Same basis, solve and collapse as ATR, using only fit rows in memory."""
    local=maps_for_rows(ks,fit,bank.land[:cfg['m']])
    if cfg['family']=='additive':
        e,ew,_=nystrom(ks['E'],local);d,dw,_=nystrom(ks['D'],local)
        ne=e.shape[1];t=cfg['t'];F=np.c_[np.sqrt(t)*e,np.sqrt(1-t)*d]
        del e,d
    else:
        F,w,_=nystrom(mixed(ks,cfg,slice(None)),local)
    fitted,beta,intercept,res=fit_ridge(F,y[fit],np.arange(len(fit)),cfg['alpha'])
    obj={'cfg':cfg,'pars':pars,'landmark_indices':bank.land[:cfg['m']],
         'intercept':intercept,'solver_residual':res}
    if cfg['family']=='additive':
        obj['E_beta']=ew@(np.sqrt(t)*beta[:ne]);obj['D_beta']=dw@(np.sqrt(1-t)*beta[ne:])
        replay=ks['E'].astype(float)@obj['E_beta']+ks['D'].astype(float)@obj['D_beta']+intercept
    else:
        obj['beta']=w@beta;replay=mixed(ks,cfg,slice(None)).astype(float)@obj['beta']+intercept
    obj['basis_to_landmark_replay_max_abs']=float(np.max(abs(fitted-replay)))
    if res>1e-7 or obj['basis_to_landmark_replay_max_abs']>1e-7:
        raise RuntimeError(('Original numerical contract failed',res,obj['basis_to_landmark_replay_max_abs']))
    return obj

def predict_chunked(bank,obj,indices,swap=False,chunk=1024):
    c=obj['cfg'];p=obj['pars'];E,Es=bank.E(c['pca']);D,Ds=bank.d,bank.ds
    li=obj['landmark_indices'];El=E[li];Dl=D[li]
    if swap:E,Es=Es,E;D,Ds=Ds,D
    out=np.empty(len(indices),float)
    for start in range(0,len(indices),chunk):
        ix=indices[start:start+chunk]
        ec=np.exp(-c['we']*(cdist(E[ix],El,'sqeuclidean')/p['E_distance_median']).astype(np.float32))
        es=np.exp(-c['we']*(cdist(Es[ix],El,'sqeuclidean')/p['E_distance_median']).astype(np.float32))
        dc=np.exp(-c['wd']*(cdist(D[ix],Dl,'sqeuclidean')/p['D_distance_median']).astype(np.float32))
        ds=np.exp(-c['wd']*(cdist(Ds[ix],Dl,'sqeuclidean')/p['D_distance_median']).astype(np.float32))
        ke=.5*(ec+es)/p['E_norm'];kd=.5*(dc+ds)/p['D_norm'];kj=.5*(ec*dc+es*ds)/p['J_norm']
        if c['family']=='additive':v=ke.astype(float)@obj['E_beta']+kd.astype(float)@obj['D_beta']
        else:
            K=kj if c['family']=='joint' else (1-c['rho'])*(c['t']*ke+(1-c['t'])*kd)+c['rho']*kj
            v=K.astype(float)@obj['beta']
        out[start:start+len(ix)]=v+obj['intercept']
    return out

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--batch',choices=['2023','2022'],required=True)
    ap.add_argument('--rep',type=int,choices=[1,2],required=True);ap.add_argument('--threads',type=int,default=2)
    args=ap.parse_args();start=time.monotonic();rep=args.rep;target=3-rep
    pf=ROOT/'protocol/experiment_protocol.json';protocol=json.loads(pf.read_text());ph=sha(pf)
    assert ph==(pf.with_suffix('.sha256')).read_text().split()[0]
    assert sha(CORE)=='e73a979dc1b976fc63ee1aa6d85ef0ea941b70ecdbae2bd1dc1afbccaea59422'
    code_hashes={'run_kernel.py':sha(__file__),'atr_core.py':sha(CORE)}
    out=ROOT/'results'/f'kernel_{args.batch}_D{rep}_Y{target}'
    if (out/'completion.json').exists():raise SystemExit('Already completed; preserve the existing run.')
    out.mkdir(parents=True,exist_ok=True);data=ROOT/'parp_data'/args.batch/'data'
    access=json.loads((data/'access_audit.json').read_text())
    assert access['protocol_sha256']==ph and access['heldout_drug_double_numeric_fields_parsed']==0
    assert not access['heldout_target_file_created']
    for name,expected in access['output_sha256'].items():
        assert sha(data/name)==expected,('Prepared data hash changed',name)
    rows=pd.read_csv(data/'eligible_features.csv').sort_values('row_id').reset_index(drop=True)
    labels=pd.read_csv(data/'development_targets.csv')
    y=rows[['row_id']].merge(labels[['row_id',f'rep{target}_target']],on='row_id',how='left',validate='one_to_one')[f'rep{target}_target'].to_numpy(float)
    tr=np.flatnonzero(rows.group.eq('train'));va=np.flatnonzero(rows.group.eq('development'))
    fit=np.sort(np.r_[tr,va]);te=np.flatnonzero(rows.group.isin(TEST_GROUPS));sel=np.r_[tr,va]
    assert np.isnan(y[te]).all() and np.isfinite(y[fit]).all()
    assert len(tr)+len(va)+len(te)==len(rows) and rows.row_id.is_unique
    dump(out/'input_manifest.json',{'protocol_sha256':ph,'core_sha256':sha(CORE),'runner_sha256':sha(__file__),
        'files':{n:sha(data/n) for n in ['eligible_features.csv','development_targets.csv','gene_expression.npz','gene_quality.csv']},
        'input_rep':rep,'target_rep':target,'counts':rows.group.value_counts().to_dict(),'test_labels_loaded':False})
    trials=[];selected={};audits=[]
    def log(event,**kw):print(json.dumps({'batch':args.batch,'rep':rep,'seconds':round(time.monotonic()-start,1),'event':event,**kw}),flush=True)
    with threadpool_limits(limits=args.threads):
        bank=FeatureBank(data,rows,tr,rep,seed=20281128,max_landmarks=1536)
        dump(out/'inner_preprocessing_audit.json',bank.audit);log('inner_preprocessing_ready')
        ks,pars=components_subset(bank,64,.1,1.,1536,sel);local=maps_for_rows(ks,sel,bank.land)
        yt=y[sel];it=np.arange(len(tr));iv=np.arange(len(tr),len(sel))
        common={'pca':64,'m':1536,'we':.1,'wd':1.}
        def evaluate(model,cfg,F):
            vl,tl,rank,res=ridge_path(F,yt,it,iv)
            records=[]
            for alpha,vloss,tloss in zip(ALPHAS,vl,tl):
                rec={'model':model,**cfg,'alpha':float(alpha),'dev_mse':float(vloss),'train_mse':float(tloss),'rank':rank,'solver_residual':res}
                trials.append(rec);records.append(rec)
            return min(records,key=cfgkey)
        e,_,_=nystrom(ks['E'],local);d,_,_=nystrom(ks['D'],local)
        candidates=[]
        for t in [.1,.5,.9]:
            F=np.c_[np.sqrt(t)*e,np.sqrt(1-t)*d]
            candidates.append(evaluate('strong_additive',{**common,'family':'additive','t':t},F));del F;gc.collect()
        selected['strong_additive']=min(candidates,key=cfgkey)
        del e,d;gc.collect();log('additive_selection_complete',dev_mse=selected['strong_additive']['dev_mse'])
        F,_,_=nystrom(ks['J'],local)
        selected['ordinary_joint']=evaluate('ordinary_joint',{**common,'family':'joint'},F)
        joint_records=[r.copy() for r in trials if r['model']=='ordinary_joint']
        del F;gc.collect();pad_candidates=[]
        for t in [.1,.5,.9]:
            for rho in [.25,.75,1.]:
                cfg={**common,'family':'PaD','t':t,'rho':rho}
                if rho==1.:
                    rr=[{**r,'model':'PaD',**cfg} for r in joint_records];trials.extend(rr)
                    pad_candidates.append(min(rr,key=cfgkey))
                else:
                    F,_,_=nystrom(mixed(ks,cfg,slice(None)),local);pad_candidates.append(evaluate('PaD',cfg,F));del F;gc.collect()
                log('PaD_candidate',t=t,rho=rho)
        selected['PaD']=min(pad_candidates,key=cfgkey)
        locked=[r for r in trials if r['model']=='PaD' and r.get('t')==.5 and r.get('rho')==.75 and r['alpha']==.01]
        assert len(locked)==1;selected['PaD_ATR_locked']={**locked[0],'model':'PaD_ATR_locked','selection':'ATR configuration fixed before PARPi'}
        pd.DataFrame(trials).to_csv(out/'kernel_trials.csv',index=False)
        del ks,bank;gc.collect();log('kernel_selection_complete')
        natural=natural_features(rows,rep);p0=natural[:,8]
        selected['natural']={'dev_mse':float(np.mean((p0[va]-y[va])**2)),'selection':'fixed formula'}
        lin=LinearRegression().fit(p0[tr,None],y[tr])
        selected['calibrated_natural']={'dev_mse':float(np.mean((lin.predict(p0[va,None])-y[va])**2)),'selection':'train-only linear calibration'}
        htrials=[]
        for leaves in [15,31]:
            for l2 in [1.,10.]:
                for iterations in [200,400]:
                    cfg={'max_leaf_nodes':leaves,'l2_regularization':l2,'max_iter':iterations,'learning_rate':.05,'min_samples_leaf':30,'early_stopping':False,'random_state':20261128}
                    model=HistGradientBoostingRegressor(**cfg).fit(natural[tr],y[tr])
                    htrials.append({**cfg,'dev_mse':float(np.mean((model.predict(natural[va])-y[va])**2))})
        selected['D_HGB']=min(htrials,key=lambda r:(r['dev_mse'],r['max_iter'],r['max_leaf_nodes'],r['l2_regularization']))
        pd.DataFrame(htrials).to_csv(out/'HGB_trials.csv',index=False)
        dump(out/'selected.json',selected);log('all_selection_frozen')
        # All selected models use a fresh outer-training preprocessing state.
        bank=FeatureBank(data,rows,fit,rep,seed=20281128,max_landmarks=1536)
        dump(out/'final_preprocessing_audit.json',bank.audit)
        ks,pars=components_subset(bank,64,.1,1.,1536,fit)
        objects={}
        for name in ['PaD','strong_additive','ordinary_joint','PaD_ATR_locked']:
            cfg={k:v for k,v in selected[name].items() if k in ['pca','m','we','wd','family','t','rho','alpha']}
            objects[name]=fit_compact(ks,pars,bank,cfg,y,fit);log('kernel_refit_complete',model=name)
        del ks;bank.dist_cache.clear();gc.collect()
        with (out/'preprocessing.pkl').open('wb') as f:pickle.dump(bank.state,f,protocol=5)
        predictions={}
        for name,obj in objects.items():
            with (out/(name+'.pkl')).open('wb') as f:pickle.dump(obj,f,protocol=5)
            with (out/(name+'.pkl')).open('rb') as f:loaded=pickle.load(f)
            p=predict_chunked(bank,loaded,te);swapped=predict_chunked(bank,loaded,te,swap=True)
            error=float(np.max(abs(p-swapped)));assert error<=2e-7 and np.isfinite(p).all()
            predictions[name]=p;audits.append({'model':name,'query_swap_max_abs':error,'solver_residual':obj['solver_residual'],'basis_to_landmark_replay_max_abs':obj['basis_to_landmark_replay_max_abs']})
            log('saved_model_replay_complete',model=name,swap_error=error)
        predictions['natural']=p0[te]
        lin=LinearRegression().fit(p0[fit,None],y[fit]);predictions['calibrated_natural']=lin.predict(p0[te,None])
        hcfg={k:v for k,v in selected['D_HGB'].items() if k!='dev_mse'}
        hgb=HistGradientBoostingRegressor(**hcfg).fit(natural[fit],y[fit]);predictions['D_HGB']=hgb.predict(natural[te])
        with (out/'D_HGB.pkl').open('wb') as f:pickle.dump(hgb,f,protocol=5)
        dump(out/'calibration.json',{'coefficient':float(lin.coef_[0]),'intercept':float(lin.intercept_)})
        results=[]
        for name,p in predictions.items():
            z=rows.iloc[te][['row_id','pair_id','hgnc_a','hgnc_b','group']].copy();z['model']=name;z['prediction']=p
            z['input_rep']=rep;z['target_rep']=target;z['batch']=args.batch;results.append(z)
        table=pd.concat(results,ignore_index=True);table.to_csv(out/'predictions.csv',index=False)
        dump(out/'numerical_audit.json',audits)
        assert code_hashes=={'run_kernel.py':sha(__file__),'atr_core.py':sha(CORE)},'Running scientific source changed'
        dump(out/'completion.json',{'status':'predictions_frozen_without_test_scores','batch':args.batch,'input_rep':rep,'target_rep':target,
            'models':list(predictions),'evaluation_rows_per_model':len(te),'test_targets_loaded':False,'protocol_sha256':ph,
            'source_code_sha256':code_hashes,
            'files':{p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!='completion.json'},
            'seconds':time.monotonic()-start})
        log('complete',rows=len(table),models=len(predictions))

if __name__=='__main__':main()
