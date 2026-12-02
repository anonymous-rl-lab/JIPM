"""Rebuild scored disagreements and the five prespecified tracking events."""
import argparse
from pathlib import Path
import pandas as pd

def run(direction_results, out):
    out.mkdir()
    harm=pd.read_csv(direction_results/'verified_foldscale/pairs.csv')
    for arm in ('PaD_v43','PaD_fold','A_match_v43','A_match_fold'):
        harm[arm+'_truth_margin']=harm[arm]*harm.truth_sign
    harm=harm.loc[harm.A_match_fold_to_PaD_fold.isin(['repaired','lost'])]
    harm.to_csv(out/'costanzo_repair_loss_margins.csv',index=False)
    t=pd.read_csv(direction_results/'native/frozen/lock_386_ledger.csv.gz')
    assert not t.resolved.any()
    five=t.loc[t.AJ_C_D,['pair_id','target_a','target_b','fold','AJ_score','AJ_sign','AJ_C_D','resolved','category']]
    assert len(five)==5
    five.to_csv(out/'locked_386_five_observed_model_events.csv',index=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direction", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.direction, args.out)
