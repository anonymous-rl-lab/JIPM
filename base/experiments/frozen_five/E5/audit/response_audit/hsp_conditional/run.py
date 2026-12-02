"""Predict one Hsp12 parent assignment after measuring only the other assignment."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

HERE=Path(__file__).resolve().parent
ENDPOINTS=('rate','duration')
MODELS=('copy','blind99','conditional')
FEATURES=('known_x_target_margin','known_x_margin_difference','known_x_static_proximity','known_x_expression_odd')
LAMBDA=.1


def static_features(frame, swapped=False):
    sa,sb,d=(frame[col].to_numpy() for col in ('s_a_kcl','s_b_kcl','d_kcl'))
    odd=frame.P_odd.to_numpy()
    if swapped:
        sa,sb=sb,sa
        odd=-odd
    da,db=np.abs(d-sa),np.abs(d-sb)
    close=np.divide(da-db,da+db,out=np.zeros_like(da),where=(da+db)>0)
    return close,odd


def features(target, supplied, target_margin, supplied_margin, frame, swapped=False):
    # 'target' designates which endpoint is being predicted. No target label is passed.
    assert target in ENDPOINTS
    supplied=np.asarray(supplied)
    sign=-1 if swapped else 1
    close,odd=static_features(frame,swapped=swapped)
    return (supplied*sign)[:,None]*np.column_stack([target_margin*sign,
             (target_margin-supplied_margin)*sign,close,odd])


def fit_agreement(x, observed_training_agreement):
    x=np.asarray(x)
    y=np.asarray(observed_training_agreement,dtype=float)
    assert len(np.unique(y))==2 and np.isfinite(x).all()
    mu,sd=x.mean(0),x.std(0)
    sd=np.where(sd>1e-12,sd,1.)
    design=np.column_stack([np.ones(len(x)),(x-mu)/sd])
    def value_grad(beta):
        logits=design@beta
        loss=np.mean(np.logaddexp(0,logits)-y*logits)+.5*LAMBDA*(beta[1:]@beta[1:])
        grad=design.T@(expit(logits)-y)/len(y)
        grad[1:]+=LAMBDA*beta[1:]
        return loss,grad
    result=minimize(value_grad,np.zeros(design.shape[1]),jac=True,method='BFGS',
                   options={'gtol':1e-9,'maxiter':200})
    gradient=np.max(np.abs(value_grad(result.x)[1]))
    assert gradient<1e-7
    return mu,sd,result.x,gradient


def score_agreement(x,fitted):
    mu,sd,beta,_=fitted
    return expit(beta[0]+((x-mu)/sd)@beta[1:])


def verify_blind_rule(inner_scores,labels,outer_scores,stored):
    """Rebuild the published gain using only legal inner predictions and labels."""
    rate,duration=inner_scores.T
    common,diff=(rate+duration)/2,(rate-duration)/2
    yr,yd=labels.T
    switch=yr!=yd
    intercept=np.where(switch,-abs(common),yr*common)
    slope=np.where(switch,yr*diff,-abs(diff))
    i=slope!=0
    breaks=-intercept[i]/slope[i]
    vals=np.r_[0.,np.unique(breaks[breaks>0])]
    candidates=np.r_[0.,1.,(vals[:-1]+vals[1:])/2,vals[-1]+1.]
    counts=((intercept[:,None]+slope[:,None]*candidates)>0).sum(0)
    ix=np.flatnonzero(counts==counts.max())
    gain=candidates[ix[np.argmin(abs(candidates[ix]-1.))]]
    nr,nd=outer_scores
    rebuilt=np.array([(nr+nd+gain*(nr-nd))/2,(nr+nd-gain*(nr-nd))/2])
    return float(np.max(abs(rebuilt-stored)))


def predict_all(folder):
    labels=pd.read_csv(folder/'labels.csv')
    pivot=labels.pivot(index=['a','b'],columns='task',values='y').dropna()[list(ENDPOINTS)]
    pair_f=pd.read_csv(folder/'blind_predictors.csv',float_precision='round_trip').set_index(['a','b'],verify_integrity=True)
    nested=pd.read_csv(folder/'nested_blind_base.csv.gz',float_precision='round_trip')
    assert set(pivot.index)==set(pair_f.index) and len(pair_f)==144
    outer_groups=nested.groupby(['a','b'],sort=True)
    assert set(outer_groups.indices)==set(pair_f.index)
    masks={gene:(labels.a.eq(gene)|labels.b.eq(gene)).to_numpy() for gene in set(labels.a)|set(labels.b)}
    predictions,diagnostics=[],[]
    for key,items in outer_groups:
        a,b=key
        pair=pair_f.loc[[key]]
        eligible={k for k in pivot.index if a not in k and b not in k}
        train_ix=pd.MultiIndex.from_frame(items[['inner_a','inner_b']].set_axis(['a','b'],axis=1))
        assert set(train_ix)==eligible and train_ix.is_unique and not ({a,b}&set(train_ix.get_level_values(0)))
        train_labels=pivot.loc[train_ix]
        train_static=pair_f.loc[train_ix]
        outer_mask=~(masks[a]|masks[b])
        assert outer_mask.sum()==pair.train_rows.iloc[0]
        counts=[np.count_nonzero(outer_mask&~(masks[x]|masks[y])) for x,y in train_ix]
        assert np.array_equal(counts,items.train_rows.to_numpy())
        inner_raw=items[['rate_score','duration_score']].to_numpy()
        outer_raw=pair[['rate_base','duration_base']].to_numpy()[0]
        published=pair[['blind99_rate','blind99_duration']].to_numpy()[0]
        blind_diff=verify_blind_rule(inner_raw,train_labels.to_numpy(),outer_raw,published)
        assert blind_diff<2e-11,(key,blind_diff)
        for t,target in enumerate(ENDPOINTS):
            j=1-t
            known=ENDPOINTS[j]
            x=features(target,train_labels[known],inner_raw[:,t],inner_raw[:,j],train_static)
            agreement=(train_labels[target]==train_labels[known]).to_numpy()
            fitted=fit_agreement(x,agreement)
            # Only this supplied sign is read from the held pair. Its target label is read by score().
            known_sign=pivot.loc[[key],known].to_numpy()
            xt=features(target,known_sign,outer_raw[t:t+1],outer_raw[j:j+1],pair)
            reverse=features(target,known_sign,outer_raw[t:t+1],outer_raw[j:j+1],pair,swapped=True)
            p=float(score_agreement(xt,fitted)[0])
            pr=float(score_agreement(reverse,fitted)[0])
            m=1 if p>=.5 else -1
            k=int(known_sign[0])
            predicted=m*k
            swap_pred=(1 if pr>=.5 else -1)*(-k)
            assert abs(p-pr)<1e-13 and predicted==-swap_pred
            assert abs(published[t])>1e-12
            predictions.append(dict(a=a,b=b,a_name=pair.a_name.iloc[0],b_name=pair.b_name.iloc[0],
                known_endpoint=known,target=target,known_sign=k,copy=k,blind99=int(np.sign(published[t])),
                conditional=predicted,p_agreement=p,blind99_margin=published[t],
                target_raw_blind_margin=outer_raw[t],known_raw_blind_margin=outer_raw[j]))
            diagnostics.append(dict(a=a,b=b,target=target,n_outer_train_rows=int(outer_mask.sum()),
                n_disjoint_meta_pairs=len(eligible),min_inner_fit_rows=min(counts),max_inner_fit_rows=max(counts),
                inner_gene_or_outer_overlap_rows=0,expected_inner_train_counts_verified=len(counts),
                blind99_rebuilt_max_abs_diff=blind_diff,reverse_probability_difference=abs(p-pr),
                reversed_call_correct=True,max_fit_gradient=fitted[-1],intercept=fitted[2][0],
                **dict(zip(FEATURES,fitted[2][1:]))))
    return pd.DataFrame(predictions),pd.DataFrame(diagnostics)


def score(predictions,folder,out):
    labels=pd.read_csv(folder/'labels.csv')
    gold=labels.rename(columns={'task':'target','y':'true_target'})
    rows=predictions.merge(gold,on=['a','b','target'],validate='one_to_one')
    assert len(rows)==len(predictions)==288
    rows['group']=np.where(rows.known_sign==rows.true_target,'stable','switch')
    for name in MODELS:
        rows[name+'_correct']=rows[name]==rows.true_target
        rows[name+'_calls_switch']=rows[name]!=rows.known_sign
    changes=[]
    for reference in ('copy','blind99'):
        delta=rows.conditional_correct.astype(int)-rows[reference+'_correct'].astype(int)
        rows['vs_'+reference]=np.select([delta>0,delta<0],['repair','loss'],default='unchanged')
        part=rows[delta.ne(0)].copy()
        part['reference']=reference
        part['change']=rows.loc[part.index,'vs_'+reference]
        changes.append(part)
    rows.to_csv(out/'pair_endpoint_ledger.csv',index=False)
    pd.concat(changes)[['a','b','a_name','b_name','known_endpoint','target','group','known_sign','true_target',
                       'copy','blind99','conditional','p_agreement','reference','change']].to_csv(out/'repairs_losses.csv',index=False)
    stats=[]
    for target,block in rows.groupby('target'):
        for g,f in [('all',block),('stable',block[block.group.eq('stable')]),('switch',block[block.group.eq('switch')])]:
            r=dict(target=target,known_endpoint=block.known_endpoint.iloc[0],group=g,n=len(f))
            for model in MODELS:
                r[model+'_correct']=int(f[model+'_correct'].sum())
                r[model+'_calls_switch']=int(f[model+'_calls_switch'].sum())
            for ref in ('copy','blind99'):
                for k in ('repair','loss'):
                    r[k+'_vs_'+ref]=int(f['vs_'+ref].eq(k).sum())
            stats.append(r)
    stats=pd.DataFrame(stats)
    stats.to_csv(out/'summary.csv',index=False)
    code=rows.pivot(index=['a','b'],columns='target',values='blind99_correct').all(axis=1)
    assert len(code)==144 and code.sum()==99
    assert stats[stats.group.eq('all')].copy_correct.eq(102).all()
    return stats


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,default=HERE/'input')
    parser.add_argument('--out',type=Path,default=HERE/'results')
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    hashes=json.loads((args.inputs/'sources.json').read_text())['compact_sha256']
    for name,h in hashes.items():
        assert hashlib.sha256((args.inputs/name).read_bytes()).hexdigest()==h
    predictions,audit=predict_all(args.inputs)
    predictions.to_csv(args.out/'raw_conditional_predictions.csv',index=False)
    audit.to_csv(args.out/'leakage_and_symmetry.csv',index=False)
    result=score(predictions,args.inputs,args.out)
    print(result.to_string(index=False))


if __name__=='__main__':
    main()
