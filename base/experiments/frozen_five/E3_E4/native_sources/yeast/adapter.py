"""Reproduce the v42 PaD direction estimand with the original per-fold kernel choice."""
import json
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits

def rbf(x, y):
    distance = np.maximum((x*x).mean(1)[:,None]+(y*y).mean(1)[None,:] - 2*x@y.T/x.shape[1],0)
    return np.exp(-distance/(2*.5**2))

def normalized(x, train):
    scale = np.sqrt(np.mean(x[train]**2,axis=0))
    return x/np.where(scale<1.e-8,1.,scale)

def folded_score(evidence, output, directional):
    frame = pd.read_csv(evidence['relation_index'])
    with np.load(evidence['retained_features'],allow_pickle=False) as values:
        x={k:values[k] for k in ['xp','xpr','xd','xdr','p','odd','y','directional']}
    if bool(x['directional'])!=directional or len(x['y'])!=len(frame):
        raise ValueError('Incompatible ordered-label/antisymmetric task or evidence alignment.')
    predictions=np.full((len(frame),2),np.nan)
    written=np.zeros(len(frame),dtype=bool)
    js=rbf(x['xp'],x['xp'])*rbf(x['xd'],x['xd'])
    jr=rbf(x['xpr'],x['xp'])*rbf(x['xdr'],x['xd'])
    for choice in json.loads(evidence['fold_choices'].read_text()):
        test=np.asarray(choice['test_indices'],int)
        if written[test].any():raise ValueError('Overlapping evaluation folds.')
        genes=set(frame.a.iloc[test])|set(frame.b.iloc[test])
        train=np.flatnonzero(~frame.a.isin(genes)&~frame.b.isin(genes))
        if len(train)!=choice['n_train']:raise ValueError('Training endpoint coverage differs.')
        w_p,w_d,w_joint=choice['weights']
        p=normalized(x['p'][:,None],train).ravel()
        odd=np.clip(normalized(x['odd'],train),-8,8)
        norm=max(float(np.mean(np.sum(odd[train]**2,axis=1))),1.e-8)
        main=w_p*(p[:,None]*p[None,:])+w_d*(odd@odd.T/norm)
        direct=main+w_joint*js
        reverse=-main+w_joint*jr
        if directional:
            direct=(direct-reverse)/2
            reverse=-direct
        y=x['y'][train]
        w=np.ones(len(train))
        if not directional:
            w=np.where(y>0,len(train)/(2*max(y.sum(),1)),len(train)/(2*max(len(train)-y.sum(),1)))
        sw=np.sqrt(w)
        vals,vec=eigh(direct[np.ix_(train,train)]*sw[:,None]*sw[None,:],check_finite=False)
        rhs=vec.T@(sw*(2*y-1))
        coef=sw*(vec@(rhs/(np.maximum(vals,0.)+len(train)*choice['regularization'])))
        predictions[test,0]=direct[np.ix_(test,train)]@coef
        predictions[test,1]=reverse[np.ix_(test,train)]@coef
        written[test]=True
    if not written.all() or not np.isfinite(predictions).all():raise ValueError('Incomplete prediction coverage.')
    result=frame[['a','b','pair']].copy()
    result['score'],result['reverse_score']=predictions.T
    result['direction']=(result.score-result.reverse_score)/2
    result['support']=(result.score+result.reverse_score)/2
    result.to_csv(output,index=False)

def pathway(evidence,output):
    with threadpool_limits(limits=1):
        folded_score(evidence,output,False)

def asymmetry(evidence,output):
    with threadpool_limits(limits=1):
        folded_score(evidence,output,True)
