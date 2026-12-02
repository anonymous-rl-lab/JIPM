"""Compare a frozen decision policy across the same simulated worlds before and after removing a source."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def compare(frame):
    keys=['pair_id','seed','truth']
    frame=frame.copy()
    use=(frame.sign_B_star*frame.sign_AJ==-1) & (frame.score_AJ.abs()>=0.05)
    frame['policy']=np.where(use, frame.sign_AJ, frame.sign_B_star)
    measured=frame.loc[frame.control=='none',keys+['policy','sign_B_star']]
    totals=[]
    ledgers=[]
    for control in ('hidden_P_context','symmetric_D'):
        masked=frame.loc[frame.control==control,keys+['policy','sign_B_star']]
        both=measured.merge(masked,on=keys,validate='one_to_one',suffixes=('_measured','_masked'))
        if len(both)!=3860 or len(both)!=len(measured) or len(both)!=len(masked):
            raise ValueError('The controls must have identical worlds, identities and directions')
        both['control']=control
        for name in ('measured','masked'):
            both['correct_'+name]=both['policy_'+name]==both.truth
            both['additive_correct_'+name]=both['sign_B_star_'+name]==both.truth
        ledgers.append(both)
        panels=[('all',both)]+list(both.groupby('seed'))
        for seed,g in panels:
            gained=g.correct_measured & ~g.correct_masked
            lost=~g.correct_measured & g.correct_masked
            n=len(g)
            net=int(gained.sum()-lost.sum())
            base=int(g.additive_correct_measured.sum()-g.additive_correct_masked.sum())
            totals.append(dict(control=control,seed=seed,worlds=n,masked_policy_correct=int(g.correct_masked.sum()),full_policy_correct=int(g.correct_measured.sum()),
                restoring_source_repairs=int(gained.sum()),restoring_source_harms=int(lost.sum()),net_restored=net,loss_delta_additive=base,
                change_in_policy_gain_relative_to_matched_additive=net-base))
    return pd.DataFrame(totals),pd.concat(ledgers,ignore_index=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('scm_csv',type=Path)
    ap.add_argument('out',type=Path)
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    totals,ledger=compare(pd.read_csv(args.scm_csv,float_precision='round_trip'))
    totals.to_csv(args.out/'same_world_controls.csv',index=False)
    ledger.to_csv(args.out/'same_world_controls_ledger.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    print(totals[totals.seed=='all'].to_string(index=False))
if __name__=='__main__':
    main()
