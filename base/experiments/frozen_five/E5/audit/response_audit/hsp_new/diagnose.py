"""Inspect the eight frozen nonzero coefficient values; fits and predictions remain fixed."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from run import BASE, HERE, KEY, SLOPES, TOL


def main():
    out=HERE/"results"
    pred=pd.read_csv(out/"frozen_scores.csv").set_index(KEY)
    trace=pd.read_csv(out/"inner_audit.csv.gz")
    names=KEY+["inner_a","inner_b"]
    truth=pd.read_csv(BASE/"results/rebuilt/calibration.csv.gz").query("model=='A'")
    frame=trace.merge(truth[names+["true_rate","true_duration"]],on=names,validate="one_to_one")
    rows=[]
    for key,group in frame.groupby(KEY,sort=True):
        f=pred.loc[key]
        rate, duration=group[["rate_base","duration_base"]].to_numpy().T
        u,v=(rate+duration)/2, (rate-duration)/2
        residual=group.expr_phen_residual.to_numpy()
        y=group[["true_rate","true_duration"]].to_numpy()
        stable=y[:,0]==y[:,1]
        scores=[]
        for b in SLOPES:
            delta=f.g*v+b*residual
            scores.append(((np.column_stack((u+delta,u-delta))*y)>TOL).all(axis=1))
        ref=scores[0]
        for b,correct in zip(SLOPES,scores):
            rows.append(dict(a=key[0],b=key[1],beta=b,
                     inner_switch_improved=int((~stable&~ref&correct).sum()),
                     inner_switch_lost=int((~stable&ref&~correct).sum()),
                     net_inner_switch=int((~stable & correct).sum()-(~stable & ref).sum()),
                     inner_previously_correct_stable_lost=int((stable&ref&~correct).sum())))
    results=pd.DataFrame(rows);results.to_csv(out/"training_slope_diagnostics.csv",index=False)
    nonzero=results.query("beta!=0")
    any_better=nonzero[nonzero.net_inner_switch>0]
    safe_better=any_better.query("inner_previously_correct_stable_lost==0")
    observations=dict(folds_with_any_nonzero_gain_switch=int(any_better[KEY].drop_duplicates().shape[0]),
                      trials_with_net_switch_gain=len(any_better), trials_with_safe_net_switch_gain=len(safe_better),
                      all_nonzero_trials=len(nonzero),
                      min_previously_correct_stable_harmed_when_net_switch_gain=int(any_better.inner_previously_correct_stable_lost.min()) if len(any_better) else None,
                      max_net_inner_switch_gain=int(nonzero.net_inner_switch.max()))
    assert len(safe_better)==0
    (out/"training_slope_diagnostics.json").write_text(json.dumps(observations,indent=2)+'\n')
    print(json.dumps(observations,indent=2))

if __name__=="__main__":
    main()
