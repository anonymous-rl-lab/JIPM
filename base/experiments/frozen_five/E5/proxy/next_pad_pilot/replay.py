"""Apply the archived Gutin 2019 repeat-proximity transformation to a fixed candidate list."""
from pathlib import Path
import argparse
import importlib.util
import json
import sys
from argparse import Namespace
import numpy as np
import pandas as pd

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def replay(root,out):
    old=root/'decisive_work'/'replays'/'supplement'
    formula=load('archived_proxy',old/'step_gain/validation/extended_repeats.py')
    sys.path.insert(0,str(old/'pad_amount_time/model'))
    from fit_historical import clock_map
    score_root=root/'decisive_design'/'score'
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from paired_score import build_lock,score
    model_file=root/'decisive_roster'/'sealed_predictions.csv'
    q=pd.read_csv(model_file).rename(columns={'a_name':'a_symbol','b_name':'b_symbol'})
    singles=pd.read_csv(old/'pad_amount_time/model/data/single_inputs.csv').set_index('symbol')
    prior,_=formula.material()
    tasks=['rate','duration']
    for t in tasks:
        refs=[]
        for r in q.itertuples():
            anchors=singles[t+'_anchor'].drop(index=[r.a_symbol,r.b_symbol],errors='ignore').dropna()
            values,_,_=clock_map(anchors,singles[t+'_color'])
            refs.append((values.get(r.a_symbol,np.nan),values.get(r.b_symbol,np.nan)))
        q[[t+'_A',t+'_B']]=refs
    ident=['a','b']
    cols=ident+['a_symbol','b_symbol','rate_A','rate_B','duration_A','duration_B']
    full=pd.concat([q[cols].assign(cohort='sealed'),prior[cols+['cohort']].query("cohort=='extension'")],ignore_index=True)
    assert len(full)==921 and not full.duplicated(ident).any()

    raw=formula.source(full)
    fitted=formula.refit(raw)
    assert (fitted.off.dropna()<=90+1e-8).all()
    fitted['duration']=(fitted.off-fitted.on).where(fitted.off>fitted.on)
    fitted['rate']=fitted.net_gfp/fitted.duration
    fitted['off_at_last_sample']=fitted.off.ge(90-1e-8)&fitted.duration.notna()
    f=fitted.groupby(ident+['rep'],as_index=False).agg(duration=('duration','median'),rate=('rate','median'),
        valid_layouts=('duration','count'),off_at_last_sample=('off_at_last_sample','max'))
    support=[]; detail=[]
    for t in tasks:
        r=f.merge(full,on=ident,validate='many_to_one')
        val=r[t]
        d=(val-r[t+'_B']).abs()-(val-r[t+'_A']).abs()
        valid=d.notna()
        r['sgn']=np.where(valid&d.gt(1e-9),1,np.where(valid&d.lt(-1e-9),-1,0))
        r['tie']=valid&d.abs().le(1e-9)
        r['valid']=valid
        r['value']=val
        r['A']=r[t+'_A'];r['B']=r[t+'_B']
        detail.append(r.assign(task=t)[ident+['cohort','rep','off_at_last_sample','valid_layouts','task','value','A','B','sgn','valid','tie']])
        for (a,b,cohort),g in r.groupby(ident+['cohort']):
            na=int(g.sgn.eq(1).sum())
            nb=int(g.sgn.eq(-1).sum())
            tie=int(g.tie.sum())
            n=na+nb+tie;good=n>=2 and max(na,nb)==n
            support.append(dict(a=a,b=b,cohort=cohort,task=t,n_repeats=n,n_A=na,n_B=nb,n_tie=tie,
                clear=good,near_sign=(1 if na>nb else -1) if good else 0, any_right_boundary=bool(g.off_at_last_sample.any())))
    support=pd.DataFrame(support)
    archive=pd.read_csv(old/'step_gain/validation/results/extended_repeat_support.csv')
    match=support.query("cohort=='extension'").merge(archive,on=ident+['task'],validate='one_to_one',suffixes=('','_old'))
    assert len(match)==794
    for col in ['n_repeats','n_A','n_B','n_tie','clear','near_sign']:
        assert match[col].eq(match[col+'_old']).all(),col
    out.mkdir(exist_ok=True,parents=True)
    support=support.query("cohort=='sealed'").drop(columns='cohort')
    support.to_csv(out/'reference_replicate_support.csv',index=False)
    pd.concat(detail).query("cohort=='sealed'").drop(columns='cohort').to_csv(out/'readout_per_repeat.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    gold=support.pivot(index=ident,columns='task',values='near_sign').reindex(columns=tasks).reset_index().rename(columns={t:'y_'+t for t in tasks})
    gold.insert(0,'study','Gutin2019_repeat_proximity_development')
    gold=gold.assign(y_rate=gold.y_rate.astype('Int64'),y_duration=gold.y_duration.astype('Int64'))
    gold.to_csv(out/'same_study_reference.csv',index=False)
    pred=pd.read_csv(score_root/'sealed_predictions.csv',dtype=str)
    pred['study']='Gutin2019_repeat_proximity_development'
    original=json.loads((score_root/'prediction_lock.json').read_text())
    for name,mask in [('all524',q.a.notna()),('primary513',q.no_registered_cross_task_exposure),('prior_prediction_free43',q.no_registered_cross_task_or_blind_prediction)]:
        folder=out/name
        folder.mkdir()
        keys=q.loc[mask,ident]
        p=folder/'fixed_predictions.csv'
        pred.merge(keys,on=ident,validate='many_to_one').to_csv(p,index=False)
        l=folder/'local_lock.json'
        build_lock(Namespace(pred=p,lock=l,ours=original['candidate'],controls=original['comparators']))
        score(Namespace(pred=p,lock=l,truth=out/'same_study_reference.csv',out=folder/'evaluation'))
    counts=dict(raw_matches=int(raw[ident].merge(q[ident],on=ident).drop_duplicates().shape[0]),
        source_raw_curve_slots=int(raw.merge(q[ident],on=ident).shape[0]), prior_checks=len(match), frozen_pairs=len(q))
    (out/'replay_notes.json').write_text(json.dumps(counts,indent=2)+'\n')
    print(counts)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('workspace',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    replay(args.workspace.resolve(),args.output)
