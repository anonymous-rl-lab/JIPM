"""All-fold counterfactual: reuse fitted C location, reset curvature uniformly, without test-label selection."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score


def run(pilot, profile_dir, direction_results, out):
    out.mkdir(parents=True,exist_ok=True)
    mod=importlib.util.spec_from_file_location('reference',pilot/'audit/independent.py')
    ref=importlib.util.module_from_spec(mod)
    mod.loader.exec_module(ref)
    frame,z,orig,configs,reverse,r,prox,scale=ref.setup(pilot)
    pars=pd.read_csv(pilot/'model/results/params.csv').set_index(['pair_id','arm'])
    nine=pd.read_csv(profile_dir/'heldout_profile_756.csv',float_precision='round_trip')
    best9=nine.sort_values(['inner_objective','gamma_index']).drop_duplicates('pair_id').set_index('pair_id')
    old=pd.read_csv(pilot/'model/results/predictions.csv').set_index(['gene_a','gene_b']).loc[list(zip(frame.a,frame.b))]
    groups=frame.groupby('pair').indices
    families=['A','B','C','position_only','best_nine']
    F={a:np.zeros(len(frame)) for a in families}
    obj_rows=[]
    for config in configs:
        pair=config['group']
        t=groups[pair]; allowed=lambda a,b:np.flatnonzero(~(frame.a.isin([a,b])|frame.b.isin([a,b])))
        train=allowed(*pair.split('|'))
        pos_eta=pars.loc[(pair,'C'),'eta']
        arguments=[(pars.loc[(pair,arm),'eta'],pars.loc[(pair,arm),'gamma']) for arm in ('A','B','C')]+[(pos_eta,0.),(best9.loc[pair,'eta'],best9.loc[pair,'gamma'])]
        def predict(tr,te,eta,gamma):
            return ref.pair_kernel_score(z,r,prox,scale,tr,te,config['weights'],config['regularization'],eta,gamma)
        for arm,(eta,gamma) in zip(families,arguments):
            F[arm][t]=predict(train,t,eta,gamma)
        # Evaluate the counterfactual under exactly the original penalized inner criterion.
        # No held-out outcome contributes to its near-optimal eligibility.
        inner=np.full(len(frame),np.nan)
        for other,query in groups.items():
            if not np.intersect1d(query,train).size:
                continue
            assert np.isin(query,train).all()
            its=np.intersect1d(train,allowed(*other.split('|')))
            inner[query]=predict(its,query,pos_eta,0.)
        assert np.array_equal(np.flatnonzero(np.isfinite(inner)),train)
        y=z['y'][train]
        se=((inner[train]-(2*y-1))**2)
        u=np.arange(1,20)/20.
        penalty=.05*np.mean((expit(np.log(u/(1-u))-pos_eta)-u)**2)
        loss=.5*(se[y==1].mean()+se[y==0].mean())+penalty
        ref_min=best9.loc[pair,'inner_objective']
        subset=nine[nine.pair_id.eq(pair)].sort_values('gamma_index')
        aidx=next(i for i in t if frame.a.iat[i]<frame.b.iat[i])
        bidx=reverse[aidx]
        margin=(F['position_only'][aidx]-F['position_only'][bidx])/2
        result={'pair':pair,'C_eta':float(pos_eta),'C_gamma':float(pars.loc[(pair,'C'),'gamma']),'position_only_c':float(.3*np.exp(pos_eta)),'position_only_objective':loss,'minimum_nine':ref_min,'relative_gap':loss/ref_min-1,'position_only_canonical_margin':margin}
        # The original nine are fixed per fold. Sensitivity to appending the extra probe is explicitly separate.
        for name,lim in [('strict',.001),('broad',.01)]:
            oldn=subset[subset['near_'+name]].chi_canonical.to_numpy()
            result['original_mixed_'+name]=bool(min(oldn)<-1e-10 and max(oldn)>1e-10)
            result['eligible_against_original_'+name]=bool(loss<=ref_min*(1+lim))
            newmin=min(ref_min,loss)
            newn=subset[subset.inner_objective.le(newmin*(1+lim))].chi_canonical.tolist()
            if loss<=newmin*(1+lim):
                newn.append(margin)
            result['expanded_mixed_'+name]=bool(min(newn)<-1e-10 and max(newn)>1e-10)
            direction=1 if frame.label.iat[aidx]==1 else -1 if frame.label.iat[bidx]==1 else None
            result['reference_min_'+name]=float(min(oldn*direction)) if direction else None
            result['reference_max_'+name]=float(max(oldn*direction)) if direction else None
        obj_rows.append(result)
    for arm in ['A','B','C']:
        np.testing.assert_allclose(F[arm],old['F_'+arm],atol=5e-9,rtol=0)
    np.testing.assert_allclose(F['A'],orig.score,atol=5e-9,rtol=0)
    ledger=frame[['a','b','pair','label']].copy()
    annotated=frame.label.eq(1)
    result={'arms':{},'margin_changes':{},'annotated_stability':{}}
    truth=z['y']
    for arm in families:
        d=(F[arm]-F[arm][reverse])/2
        ledger['F_'+arm],ledger['d_'+arm]=F[arm],d
        result['arms'][arm]={'n_known':int(annotated.sum()),'known_correct':int((d[annotated]>0).sum()),
                             'F_auroc':roc_auc_score(truth,F[arm]),'d_auroc':roc_auc_score(truth,d)}
    for before in ['A','B','C','best_nine']:
        diff=ledger.d_position_only-ledger['d_'+before]
        ledger['position_minus_'+before]=diff
        src=ledger['d_'+before]; dest=ledger.d_position_only
        outcome={'better':int((diff[annotated]>1e-10).sum()),'worse':int((diff[annotated]<-1e-10).sum()),'same':int((diff[annotated].abs()<=1e-10).sum()),'repairs':ledger.loc[annotated&src.lt(0)&dest.gt(0),'pair'].tolist(),'losses':ledger.loc[annotated&src.gt(0)&dest.lt(0),'pair'].tolist(),
                  'unannotated_direction_changes':ledger.loc[ledger.a.lt(ledger.b)&~ledger.pair.isin(ledger.loc[annotated,'pair'])&(src*dest<0),'pair'].tolist()}
        result['margin_changes'][before+'_to_position_only']=outcome
    protected=pd.read_csv(direction_results/'entries/jonikas_paired.csv')
    flags=protected.loc[protected.target.eq(1),['pair','matched_additive_margin','paired_effect_vs_additive']]
    a=ledger[annotated].merge(flags,on='pair',validate='one_to_one')
    ob=pd.DataFrame(obj_rows)
    a=a.merge(ob,on='pair',validate='one_to_one')
    for tol in ['strict','broad']:
        result['annotated_stability'][tol]={'original_nine_mixed':a.loc[a['original_mixed_'+tol],'pair'].tolist(),
                                        'sensitivity_after_appending_mixed':a.loc[a['expanded_mixed_'+tol],'pair'].tolist(),
                                        'n_appended_point_qualifies_against_original_min':int(a['eligible_against_original_'+tol].sum())}
    ledger.to_csv(out/'jonikas_168_ordered.csv',index=False)
    a.to_csv(out/'jonikas_21_annotated.csv',index=False)
    ob.to_csv(out/'jonikas_84_objectives.csv',index=False)
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for field in ('pilot','profile','direction','out'):
        ap.add_argument('--'+field,type=Path,required=True)
    a=ap.parse_args(); run(a.pilot,a.profile,a.direction,a.out)
