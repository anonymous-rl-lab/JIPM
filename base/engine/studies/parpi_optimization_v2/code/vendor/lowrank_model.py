"""Warm-pair B+L: independent gene biases, calibrated D and symmetric factors.

The linear background is solved exactly conditional on the factors (variable
projection). This is one joint penalized objective, not prediction stacking.
Only fit_indices are used for target statistics, initialization and fitting.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve, eigh
from scipy.optimize import minimize


def functional_features(rows, rep, mode='SI'):
    """Exchange-invariant features from the legal input repeat only."""
    a=rows[f'rep{rep}_ut_a'].to_numpy(float)
    b=rows[f'rep{rep}_ut_b'].to_numpy(float)
    da=rows[f'rep{rep}_drug_a'].to_numpy(float)
    db=rows[f'rep{rep}_drug_b'].to_numpy(float)
    ab=rows[f'rep{rep}_ut_ab'].to_numpy(float)
    sa,sb=da-a,db-b
    if mode=='none':
        return np.empty((len(rows),0)),[]
    if mode=='SI':
        return np.c_[da+db,ab-a-b],['drug_single_sum','untreated_interaction']
    if mode=='D10':
        return (np.c_[a+b,abs(a-b),da+db,abs(da-db),(a-b)*(da-db),ab,
                       sa+sb,abs(sa-sb),ab+sa+sb,ab-a-b],
                ['ut_sum','ut_absdiff','drug_sum','drug_absdiff','contrast_product',
                 'ut_ab','shift_sum','shift_absdiff','natural','ut_interaction'])
    raise ValueError('Unknown feature mode '+mode)


class ProfileObjective:
    """0.5 SSE over unordered observed pairs + independent ridge penalties."""
    def __init__(self, ia, ib, z, x, n_genes, rank, lambda_factor,
                 lambda_bias, lambda_functional,loss_mode='symmetric',
                 background_design=None,background_penalty=None,prepared_background=None):
        self.ia=np.asarray(ia,int);self.ib=np.asarray(ib,int)
        self.z=np.asarray(z,float);self.n=int(n_genes);self.rank=int(rank)
        self.lambda_factor=float(lambda_factor)
        self.lambda_bias=float(lambda_bias)
        self.lambda_functional=float(lambda_functional)
        if loss_mode not in ['symmetric','directed']:
            raise ValueError('Unknown pair loss '+loss_mode)
        self.loss_mode=loss_mode
        m=len(z)
        incidence=sparse.csr_matrix((np.ones(2*m),
            (np.r_[np.arange(m),np.arange(m)],np.r_[self.ia,self.ib])),shape=(m,self.n))
        self.design=sparse.hstack([sparse.csr_matrix(np.ones((m,1))),incidence,
                                  sparse.csr_matrix(x)],format='csr')
        self.penalty=np.r_[0.,np.full(self.n,lambda_bias),
                           np.full(x.shape[1],lambda_functional)]
        if background_design is not None:
            self.design=(background_design if sparse.issparse(background_design)
                         else np.asarray(background_design,dtype=float))
            self.penalty=np.asarray(background_penalty,float)
            if self.design.shape[0]!=m or self.penalty.shape!=(self.design.shape[1],):
                raise ValueError('Custom background/penalty dimensions differ.')
            if np.any(self.penalty<0):raise ValueError('Negative background ridge.')
        if prepared_background is None:
            prepared_background=prepare_background(self.design,self.penalty)
        else:
            if prepared_background['design'].shape!=self.design.shape or not np.array_equal(prepared_background['penalty'],self.penalty):
                raise ValueError('Prepared background shape/penalties differ.')
            # Caller shares the same immutable design object between trials.
            if prepared_background['design'] is not self.design:
                raise ValueError('Prepared background must reference the identical design array.')
        self.chol=prepared_background['chol']
        self.background_condition_number=prepared_background['condition_number']
        self.latest={}

    def unpack(self,theta):
        count=self.rank*self.n
        return theta[:count].reshape(self.rank,self.n),theta[count:].reshape(self.rank,self.n)

    def background(self,latent):
        rhs=self.design.T@(self.z-latent)
        w=cho_solve(self.chol,rhs,check_finite=False)
        return w,np.asarray(self.design@w)

    def evaluate(self,theta,remember=True):
        u,v=self.unpack(np.asarray(theta,float))
        oriented=u.T@v
        latent_matrix=.5*(oriented+oriented.T)
        latent=latent_matrix[self.ia,self.ib]
        w,background=self.background(latent)
        error=background+latent-self.z
        residual=np.zeros((self.n,self.n))
        antisymmetric=.5*(oriented[self.ia,self.ib]-oriented[self.ib,self.ia])
        if self.loss_mode=='symmetric':
            antisymmetric=np.zeros_like(error)
        residual[self.ia,self.ib]=error+antisymmetric
        residual[self.ib,self.ia]=error-antisymmetric
        gu=.5*(v@residual.T)+self.lambda_factor*u
        gv=.5*(u@residual)+self.lambda_factor*v
        data_loss=.5*float(error@error)+.5*float(antisymmetric@antisymmetric)
        factor_penalty=.5*self.lambda_factor*(float(np.sum(u*u))+float(np.sum(v*v)))
        background_penalty=.5*float(np.dot(self.penalty,w*w))
        loss=data_loss+factor_penalty+background_penalty
        gradient=np.r_[gu.ravel(),gv.ravel()]
        if remember:
            self.latest=dict(theta=np.array(theta,copy=True),w=w.copy(),error=error,
                objective=loss,data_loss=data_loss,factor_penalty=factor_penalty,
                background_penalty=background_penalty,gradient=gradient,
                antisymmetric_mse=float(np.mean(antisymmetric**2)))
        return loss,gradient

    def initialization(self,method,seed):
        if self.rank==0:
            return np.empty(0)
        if method=='random':
            rng=np.random.RandomState(seed)
            return rng.normal(0,.1,size=2*self.rank*self.n)
        if method!='spectral':
            raise ValueError('Unknown initialization '+method)
        _,base=self.background(np.zeros(len(self.z)))
        residual=self.z-base
        matrix=np.zeros((self.n,self.n))
        matrix[self.ia,self.ib]=residual
        matrix[self.ib,self.ia]=residual
        density=2*len(residual)/(self.n*(self.n-1))
        values,vectors=eigh(matrix/density,check_finite=False)
        if self.loss_mode=='directed':
            chosen=np.argsort(abs(values))[::-1][:self.rank]
            u=np.sqrt(abs(values[chosen]))[:,None]*vectors[:,chosen].T
            v=np.sign(values[chosen])[:,None]*u
            return np.r_[u.ravel(),v.ravel()]
        positive=np.flatnonzero(values>0)[::-1][:self.rank]
        negative=np.flatnonzero(values<0)[:self.rank]
        up=np.zeros((self.rank,self.n));vn=np.zeros_like(up)
        for k,j in enumerate(positive):up[k]=np.sqrt(values[j])*vectors[:,j]
        for k,j in enumerate(negative):vn[k]=np.sqrt(-values[j])*vectors[:,j]
        # Sym((up+vn)^T(up-vn)) has the selected positive and negative modes.
        u,v=up+vn,up-vn
        return np.r_[u.ravel(),v.ravel()]


def prepare_background(design,penalty):
    """Cache one dense or sparse linear normal-equation factorization."""
    penalty=np.asarray(penalty,float)
    gram=design.T@design
    if sparse.issparse(gram):gram=gram.toarray()
    gram=np.asarray(gram,dtype=float)
    gram.flat[::len(gram)+1]+=penalty
    condition=float(np.linalg.cond(gram)) if len(gram)<=512 else None
    chol=cho_factor(gram,lower=True,check_finite=False,overwrite_a=False)
    return dict(design=design,penalty=penalty.copy(),chol=chol,condition_number=condition)


@dataclass
class LowRankModel:
    gene_ids: np.ndarray
    U: np.ndarray
    V: np.ndarray
    background_weights: np.ndarray
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    target_center: float
    target_scale: float
    input_rep: int
    feature_mode: str
    diagnostics: dict

    def predict_components(self,rows):
        lookup={str(g):i for i,g in enumerate(self.gene_ids)}
        a=rows.hgnc_a.astype(str).map(lookup).fillna(-1).to_numpy(int)
        b=rows.hgnc_b.astype(str).map(lookup).fillna(-1).to_numpy(int)
        x,_=functional_features(rows,self.input_rep,self.feature_mode)
        x=(x-self.feature_mean)/self.feature_scale
        n=len(self.gene_ids);w=self.background_weights
        main=np.full(len(rows),w[0])+x@w[1+n:]
        gene=np.zeros(len(rows));latent=np.zeros(len(rows))
        ma=a>=0;mb=b>=0;both=ma&mb
        gene[ma]+=w[1+a[ma]];gene[mb]+=w[1+b[mb]]
        latent[both]=.5*(np.sum(self.U[:,a[both]]*self.V[:,b[both]],axis=0)
                          +np.sum(self.U[:,b[both]]*self.V[:,a[both]],axis=0))
        return dict(functional_and_intercept=main*self.target_scale+self.target_center,
                    gene_bias=gene*self.target_scale,latent=latent*self.target_scale,
                    prediction=(main+gene+latent)*self.target_scale+self.target_center,
                    unseen_gene_pair=~both)

    def predict(self,rows):
        return self.predict_components(rows)['prediction']

    def save(self,prefix):
        prefix=Path(prefix);prefix.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(str(prefix)+'.npz',gene_ids=self.gene_ids,U=self.U,V=self.V,
            background_weights=self.background_weights,feature_mean=self.feature_mean,
            feature_scale=self.feature_scale,target_center=self.target_center,
            target_scale=self.target_scale,input_rep=self.input_rep,
            feature_mode=np.asarray(self.feature_mode))
        Path(str(prefix)+'.json').write_text(json.dumps(self.diagnostics,indent=2,allow_nan=False)+'\n')

    @classmethod
    def load(cls,prefix):
        prefix=Path(prefix)
        with np.load(str(prefix)+'.npz',allow_pickle=False) as z:
            c={k:z[k].copy() for k in z.files}
        c['input_rep']=int(c['input_rep']);c['feature_mode']=str(c['feature_mode'])
        c['target_center']=float(c['target_center']);c['target_scale']=float(c['target_scale'])
        return cls(**c,diagnostics=json.loads(Path(str(prefix)+'.json').read_text()))


def fit_lowrank(rows,y,fit_indices,*,input_rep=1,rank=8,feature_mode='SI',
                lambda_factor=.5,lambda_bias=1.,lambda_functional=.01,
                initialization='spectral',seed=20261128,maxiter=2500,
                ftol=1e-12,gtol=1e-6,loss_mode='symmetric'):
    """Fit full supplied training split; prediction rows need no target column.

    Cold IDs receive zero ID corrections and zero free-factor interaction.
    This warm smoke model is not claimed to implement an RNA-inductive latent
    path. It retains a functional baseline for unseen IDs.
    """
    start=time.perf_counter();fit=np.asarray(fit_indices,int)
    if min(lambda_factor,lambda_bias,lambda_functional)<0 or lambda_bias==0 or lambda_functional==0:
        raise ValueError('Bias and functional ridge must be positive; factor ridge nonnegative.')
    rr=rows.iloc[fit]
    yy=np.asarray(y,float)[fit]
    if not np.isfinite(yy).all():raise ValueError('Training targets must be finite.')
    ids=np.asarray(sorted(set(rr.hgnc_a.astype(str))|set(rr.hgnc_b.astype(str))))
    lookup={g:i for i,g in enumerate(ids)}
    ia=rr.hgnc_a.astype(str).map(lookup).to_numpy(int)
    ib=rr.hgnc_b.astype(str).map(lookup).to_numpy(int)
    if np.any(ia==ib):raise ValueError('Diagonal labels are not allowed.')
    if len(set(zip(np.minimum(ia,ib),np.maximum(ia,ib))))!=len(fit):
        raise ValueError('Only one row per unordered pair is allowed.')
    if not 0<=rank<len(ids):raise ValueError('Invalid rank.')
    raw,names=functional_features(rr,input_rep,feature_mode)
    mu=raw.mean(axis=0);scale=raw.std(axis=0);scale=np.where(scale>1e-10,scale,1.)
    x=(raw-mu)/scale
    center=float(yy.mean());ys=float(yy.std());ys=ys if ys>0 else 1.
    z=(yy-center)/ys
    obj=ProfileObjective(ia,ib,z,x,len(ids),rank,lambda_factor,lambda_bias,lambda_functional,
                         loss_mode=loss_mode)
    theta0=obj.initialization(initialization,seed)
    initial_loss,initial_gradient=obj.evaluate(theta0)
    history=[(initial_loss,float(np.max(np.abs(initial_gradient))) if len(initial_gradient) else 0.)]
    def callback(theta):
        if not np.array_equal(obj.latest['theta'],theta):obj.evaluate(theta)
        history.append((obj.latest['objective'],float(np.max(np.abs(obj.latest['gradient'])))))
    if rank:
        result=minimize(obj.evaluate,theta0,jac=True,method='L-BFGS-B',callback=callback,
                        options=dict(maxiter=int(maxiter),ftol=ftol,gtol=gtol,maxls=50,maxcor=20))
        theta=result.x
        success=bool(result.success);message=str(result.message);iterations=int(result.nit)
        evaluations=int(result.nfev)
    else:
        theta=theta0;success=True;message='Exact penalized linear background solve';iterations=0;evaluations=1
    final_loss,gradient=obj.evaluate(theta)
    if not np.isfinite(final_loss) or not np.isfinite(theta).all():
        raise FloatingPointError('Non-finite low-rank fit.')
    u,v=obj.unpack(theta);w=obj.latest['w']
    stationarity=np.asarray(obj.design.T@obj.latest['error'])+obj.penalty*w
    digest=hashlib.sha256()
    for a in [np.asarray(ia,dtype='<i8'),np.asarray(ib,dtype='<i8'),np.asarray(yy,dtype='<f8'),np.asarray(raw,dtype='<f8')]:digest.update(a.tobytes())
    previous=history[-2][0] if len(history)>1 else initial_loss
    diagnostics=dict(model='joint B+L symmetric factor smoke model',input_rep=int(input_rep),
        feature_mode=feature_mode,feature_names=names,rank=int(rank),matrix_rank_bound=2*int(rank),
        loss_mode=loss_mode,antisymmetric_training_mse=obj.latest['antisymmetric_mse']*ys**2,
        n_training_pairs=len(fit),n_training_genes=len(ids),seed=int(seed),initialization=initialization,
        lambda_factor=float(lambda_factor),lambda_bias=float(lambda_bias),lambda_functional=float(lambda_functional),
        objective=('0.5 unordered symmetric normalized-target SSE' if loss_mode=='symmetric' else
                   '0.25 sum(forward squared error + reverse squared error)')+
                   ' + 0.5 lambda_factor*(||U||^2+||V||^2) + 0.5 lambda_bias*||b||^2 + 0.5 lambda_functional*||beta||^2; intercept unpenalized',
        fitting='variable projection; exact ridge background conditional on every factor iterate',
        normalization='training targets mean/std; training functional feature mean/std only',
        target_center=center,target_scale=ys,training_input_sha256=digest.hexdigest(),
        initial_objective=float(initial_loss),final_objective=float(final_loss),
        data_loss_normalized=obj.latest['data_loss'],factor_penalty=obj.latest['factor_penalty'],
        background_penalty=obj.latest['background_penalty'],train_mse=float(np.mean(obj.latest['error']**2)*ys**2),
        success=success,message=message,iterations=iterations,function_evaluations=evaluations,
        maxiter=int(maxiter),ftol=float(ftol),gtol=float(gtol),
        gradient_inf_norm=float(np.max(np.abs(gradient))) if len(gradient) else 0.,
        background_stationarity_inf_norm=float(np.max(np.abs(stationarity))),
        background_condition_number=obj.background_condition_number,
        last_objective_relative_change=abs(final_loss-previous)/max(1.,abs(previous),abs(final_loss)),
        objective_history_tail=[dict(objective=l,gradient_inf_norm=g) for l,g in history[-20:]],
        runtime_seconds=time.perf_counter()-start,
        cold_policy='Zero ID correction/free latent for unseen gene; functional baseline retained; not an RNA-inductive latent claim',
        no_development_targets_used_for_fit=True,no_test_targets_read=True)
    return LowRankModel(ids,u.copy(),v.copy(),w.copy(),mu,scale,center,ys,int(input_rep),feature_mode,diagnostics)


def fit_design_lowrank(ia,ib,y,background_design,background_penalty,*,rank=8,n_genes=None,
                      lambda_factor=.5,loss_mode='directed',initialization='spectral',
                      seed=20261128,maxiter=2500,ftol=1e-12,gtol=1e-6,
                      prepared_background=None):
    """Generic B+L interface for a caller-owned fitted background design.

    Supply TRAINING rows/labels only. background_design includes its intercept;
    background_penalty is a nonnegative diagonal ridge vector (intercept=0).
    The caller owns feature scaling, column identities and prediction designs.
    Returned factors and background coefficients are in normalized target units.
    predict_design_lowrank restores the raw target scale. This function writes
    no files and accesses no data paths.
    """
    start=time.perf_counter()
    ia=np.asarray(ia,int);ib=np.asarray(ib,int);y=np.asarray(y,float)
    if not np.isfinite(y).all():raise ValueError('Training labels must be finite.')
    if n_genes is None:n_genes=int(max(ia.max(),ib.max())+1)
    center=float(y.mean());scale=float(y.std());scale=scale if scale>0 else 1.
    obj=ProfileObjective(ia,ib,(y-center)/scale,np.empty((len(y),0)),n_genes,rank,
        lambda_factor,1.,1.,loss_mode=loss_mode,background_design=background_design,
        background_penalty=background_penalty,prepared_background=prepared_background)
    theta0=obj.initialization(initialization,seed)
    initial=obj.evaluate(theta0)[0]
    if rank:
        opt=minimize(obj.evaluate,theta0,jac=True,method='L-BFGS-B',
            options=dict(maxiter=maxiter,ftol=ftol,gtol=gtol,maxls=50,maxcor=20))
        theta=opt.x;success=bool(opt.success);message=str(opt.message)
        iterations=int(opt.nit);evaluations=int(opt.nfev)
    else:
        theta=theta0;success=True;message='Exact background solve';iterations=0;evaluations=1
    final,grad=obj.evaluate(theta)
    u,v=obj.unpack(theta)
    result=dict(U=u.copy(),V=v.copy(),background_weights=obj.latest['w'].copy(),
                target_center=center,target_scale=scale)
    result['diagnostics']=dict(rank=rank,n_genes=n_genes,n_train=len(y),loss_mode=loss_mode,
        lambda_factor=lambda_factor,initialization=initialization,seed=seed,
        initial_objective=float(initial),final_objective=float(final),
        train_mse=float(np.mean(obj.latest['error']**2)*scale**2),
        antisymmetric_training_mse=obj.latest['antisymmetric_mse']*scale**2,
        gradient_inf_norm=float(np.max(abs(grad))) if len(grad) else 0.,
        background_stationarity_inf_norm=float(np.max(abs(obj.design.T@obj.latest['error']+
                                                            obj.penalty*obj.latest['w']))),
        success=success,message=message,iterations=iterations,function_evaluations=evaluations,
        runtime_seconds=time.perf_counter()-start,normalization='training y mean/std',
        no_file_access=True)
    return result


def predict_design_lowrank(model,ia,ib,background_design):
    ia=np.asarray(ia,int);ib=np.asarray(ib,int)
    u,v=model['U'],model['V']
    latent=.5*(np.sum(u[:,ia]*v[:,ib],axis=0)+np.sum(u[:,ib]*v[:,ia],axis=0))
    base=np.asarray(background_design@model['background_weights']).ravel()
    return model['target_center']+model['target_scale']*(base+latent)


def load_development(root,year=2023,input_rep=1):
    root=Path(root);data=root/'parp_data'/str(year)/'data'
    feature_path=data/'eligible_features.csv';target_path=data/'development_targets.csv'
    rows=pd.read_csv(feature_path)
    rows=rows[rows.group.isin(['train','development'])].copy().sort_values('row_id').reset_index(drop=True)
    targets=pd.read_csv(target_path)
    if not set(targets.group)<={'train','development'}:raise ValueError('Outer targets forbidden.')
    if set(rows.row_id)!=set(targets.row_id):raise ValueError('Training/development identities differ.')
    indexed=targets.set_index('row_id').loc[rows.row_id]
    for col in ['pair_id','hgnc_a','hgnc_b','group']:
        if not np.array_equal(rows[col].to_numpy(),indexed[col].to_numpy()):raise ValueError('Identity mismatch '+col)
    y=indexed[f'rep{3-input_rep}_target'].to_numpy(float)
    tr=np.flatnonzero(rows.group.eq('train'));dev=np.flatnonzero(rows.group.eq('development'))
    provenance=dict(year=int(year),input_rep=int(input_rep),target_rep=int(3-input_rep),
        feature_sha256=hashlib.sha256(feature_path.read_bytes()).hexdigest(),
        development_target_sha256=hashlib.sha256(target_path.read_bytes()).hexdigest(),
        n_train=len(tr),n_development=len(dev),outer_rows_in_working_table=0,
        read_target_file='development_targets.csv only')
    return rows,y,tr,dev,provenance
