"""Train a one-threshold protected switch decision only on the pre-existing multicondition-free OOF predictions."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

KEY=['a','b']
MODELS=['P_D_T','B2_readout']
TASKS=['rate','duration']
TOL=1e-10

def load_scores(frame, cols):
    pieces=[]
    for mod in MODELS:
        d=frame[frame.model.eq(mod)]
        if d.duplicated(KEY+['task']).any():
            raise ValueError('Unresolved duplicate scores')
        m=d.pivot(index=KEY,columns='task',values='score')[TASKS]
        m.columns=[mod+'_'+t for t in TASKS]
        pieces.append(m)
    result=pd.concat(pieces,axis=1,join='inner').dropna()
    assert len(result)==len(cols)
    return result

def signed(v):
    return np.where(abs(v)<=TOL,0,np.sign(v))

def opportunities(d):
    base=signed(d[[MODELS[0]+'_'+t for t in TASKS]].to_numpy())
    ctrl=d[[MODELS[1]+'_'+t for t in TASKS]].to_numpy()
    cue=signed(ctrl)
    available=(np.prod(base,axis=1)>0)&(np.prod(cue,axis=1)<0)
    return base,cue,available,abs(ctrl).min(axis=1)

def infer(d,threshold):
    base,cue,eligible,strength=opportunities(d)
    gate=eligible&(strength>=threshold)
    out=d.copy()
    for i,t in enumerate(TASKS):
        out['base_'+t]=base[:,i]
        out['adjusted_'+t]=np.where(gate,cue[:,i],base[:,i])
    out['B2_switch_opportunity']=eligible
    out['B2_min_abs_logit']=strength
    out['accepted']=gate
    return out

def fit(oof,truth):
    eligible=opportunities(oof)[2]
    cutoffs=np.r_[np.inf,np.unique(opportunities(oof)[3][eligible])]
    rows=[]
    for threshold in cutoffs:
        d=infer(oof,threshold).join(truth,validate='one_to_one')
        switch=d.y_rate!=d.y_duration
        old=(d.base_rate==d.y_rate)&(d.base_duration==d.y_duration)
        new=(d.adjusted_rate==d.y_rate)&(d.adjusted_duration==d.y_duration)
        rows.append(dict(threshold=threshold,accepted=int(d.accepted.sum()),true_switch_both=int((switch&new).sum()),stable_retained=int((~switch&old&new).sum()),stable_lost=int((~switch&old&~new).sum()),stable_new=int((~switch&~old&new).sum())))
    result=pd.DataFrame(rows)
    choice=result[result.stable_lost.eq(0)].sort_values(['true_switch_both','accepted','threshold'],ascending=[False,True,False]).iloc[0]
    return choice,result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    w=args.work
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    if (out/'early_gate_lock.json').exists():
        raise ValueError('Use new results folder.')
    p36=w/'hsp36/hsp36'
    p56=w/'hsp56/hsp56'
    lam=json.loads((p36/'diagnostics/pad_fit.json').read_text())['lambda']['P_D_T']
    o1=pd.read_csv(p36/'diagnostics/pad_oof.csv',float_precision='round_trip').query("model=='P_D_T' and lambda_ridge==@lam")
    o2=pd.read_csv(p36/'predictions/controls_dev_oof.csv',float_precision='round_trip').query("model=='B2_readout'")
    assert len(o1)==len(o2)==280
    aligned=o1.merge(o2,on=KEY+['task'],validate='one_to_one')
    assert (aligned.y_x==aligned.y_y).all()
    tr=pd.read_csv(p36/'inputs/train.csv')
    for r in o2.itertuples():
        valid=(~tr.a.isin([r.a,r.b]))&(~tr.b.isin([r.a,r.b]))&(tr.task==r.task)
        assert int(valid.sum())==r.n_train
    truth=tr.pivot(index=KEY,columns='task',values='y')[TASKS].dropna().add_prefix('y_')
    assert len(truth)==52
    oof=load_scores(pd.concat([o1,o2]),truth)
    assert oof.index.equals(truth.index)
    choice,grid=fit(oof,truth)
    grid.to_csv(out/'early_gate_oof_grid.csv',index=False)
    oof.assign(**truth).reset_index().to_csv(out/'early_gate_oof52.csv',index=False)
    refs=pd.read_csv(p56/'predictions/references.csv',float_precision='round_trip')
    roster=pd.read_csv(p36/'inputs/test_pairs.csv')
    assert len(roster)==36
    queries=load_scores(refs,range(92))
    predictions=infer(queries,choice.threshold)
    predictions['panel']=np.where(predictions.index.isin(pd.MultiIndex.from_frame(roster)),'hsp36','hsp56')
    assert predictions.panel.value_counts().to_dict()=={'hsp56':56,'hsp36':36}
    f=out/'early_gate_sealed92.csv'
    predictions.to_csv(f,float_format='%.17g')
    lock=dict(development_double_pairs=52,development_switch=int((truth.y_rate!=truth.y_duration).sum()),oof_opportunities=int(opportunities(oof)[2].sum()),threshold=float(choice.threshold) if np.isfinite(choice.threshold) else 'bypass',source_ridge=lam,selected_oof_switch_both=int(choice.true_switch_both),selected_oof_stable_lost=int(choice.stable_lost),selected_oof_interventions=int(choice.accepted),prediction_sha256=hashlib.sha256(f.read_bytes()).hexdigest())
    (out/'early_gate_lock.json').write_text(json.dumps(lock,indent=2)+'\n')
    print(lock)
if __name__=='__main__': main()
