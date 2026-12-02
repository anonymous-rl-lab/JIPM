"""Describe the limits of a pure confidence veto and the complete J/AJ overlap; no tuning."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from test_policy import read, signs, sha


def main(root,out):
    lock=json.loads((out/'decision_lock.json').read_text())
    rows=[]
    dev_status=json.loads((root/'development_selection.json').read_text())
    with np.load(root/'all_candidate_scores.npz',allow_pickle=False) as pack:
        names=pack['candidate_ids'].tolist()
        dev={'y':pack['development_truth']}
        for n in ('AJ','B_star','J'):
            dev[n]=pack['development_scores'][:,names.index(dev_status['selected'][n]['descriptor']['candidate_id'])]
    c=read(root/'confirmation_all_relation_predictions.csv')
    c=c[c.control=='none']
    conf=dict(y=c.truth.to_numpy(),**{k:c['score_'+k].to_numpy() for k in ('AJ','B_star','J')})
    for name,q in [('development',dev),('known_confirmation',conf)]:
        a,b,j,y=q['AJ'],q['B_star'],q['J'],q['y']
        old=(signs(a)*signs(b)==-1)&(abs(a)>=.05)
        repair=old&(signs(a)==y)
        harm=old&(signs(a)!=y)
        boundary=float(np.min(abs(a[repair])))
        prevent=harm&(abs(a)<boundary)
        rows.append({'split':name,'original_switches':int(old.sum()),'original_repairs':int(repair.sum()),'original_harms':int(harm.sum()),
            'J_agrees_on_original_repairs':int((repair&(signs(j)==signs(a))).sum()),'J_agrees_on_original_harms':int((harm&(signs(j)==signs(a))).sum()),
            'min_abs_AJ_on_original_repairs':boundary,
            'max_old_harms_preventable_by_any_single_AJ_threshold_without_repair_loss_within_this_split':int(prevent.sum()),
            'status':'descriptive, scan-free identity; no fitting or selection using this diagnostic'})
    pd.DataFrame(rows).to_csv(out/'confidence_and_consensus_diagnostic.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    a=parser.parse_args();main(a.source,a.out)
