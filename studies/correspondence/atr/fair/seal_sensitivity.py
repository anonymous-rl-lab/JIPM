"""Audit equal tuning budgets, seal all predictions and summarize training-only choices."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ARMS = ("sync","independent")
JOBS = [f"r{r}_f{f}_D{d}_Y{3-d}" for r in range(2) for f in range(5) for d in (1,2)]
KEYS = ["row_id","pair_id","hgnc_a","hgnc_b","gene_a","gene_b","repeat","fold","input_rep","target_rep"]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(args):
    pred_files, winners, audits = {}, [], []
    grid = {(e,d,a) for e in (.1,.5) for d in (1.,2.,4.) for a in (.0001,.001,.01,.1,1.,10.)}
    frozen = (.1,1.,.01)
    for job in JOBS:
        jobdir = args.output / job
        receipt = json.loads((jobdir/"training_complete.json").read_text())
        path = jobdir/"predictions.csv.gz"
        digest = sha(path)
        assert digest == receipt["predictions_sha256"]
        assert receipt['outer_labels_loaded'] is False
        assert sha(jobdir/'inner_grid.csv')==receipt['inner_grid_sha256']
        assert receipt['inner_landmark_sha256'] != receipt['outer_landmark_sha256']
        df = pd.read_csv(path)
        assert len(df)==3150 and df.pair_id.nunique()==3150 and df.row_id.nunique()==3150
        assert np.isfinite(df[['pred_sync','pred_independent']].to_numpy()).all()
        assert 'truth' not in df and not any(c.endswith('_target') for c in df)
        config = json.loads((jobdir/"selected.json").read_text())
        table = pd.read_csv(jobdir/'inner_grid.csv')
        original = json.loads((args.prepared/'results'/job/'selected_configs.json').read_text())['joint']
        assert original['pca']==64 and original['m']==1536
        assert tuple(original[k] for k in ['we','wd','alpha']) == frozen
        frozen_row = table[(table.arm=='sync')&(table.we==frozen[0])&(table.wd==frozen[1])&(table.alpha==frozen[2])]
        err = abs(frozen_row.dev_mse.item() - original['dev_mse'])
        assert err < 1.e-6, (job,err)
        primary = None
        if args.primary:
            primary = df.merge(pd.read_csv(args.primary/job/'predictions.csv.gz'),
                               on=KEYS,how='inner',validate='one_to_one',suffixes=('_fair','_fixed'))
            assert len(primary)==3150
        for arm in ARMS:
            sub = table.query("arm==@arm")
            assert len(sub)==36 and set(zip(sub.we,sub.wd,sub.alpha))==grid
            cfg = config[arm]
            chosen = tuple(cfg[k] for k in ['we','wd','alpha'])
            win = sub[(sub.we==chosen[0])&(sub.wd==chosen[1])&(sub.alpha==chosen[2])]
            assert abs(win.dev_mse.item()-cfg['dev_mse'])<1e-12
            assert win.dev_mse.item() <= sub.dev_mse.min() + 1.1e-10
            second = sub.sort_values("dev_mse").dev_mse.iloc[1]
            pred_err = None
            if primary is not None and chosen==frozen:
                pred_err = float((primary['pred_'+arm+'_fair']-primary['pred_'+arm+'_fixed']).abs().max())
                assert pred_err<1.e-7,(job,arm,pred_err)
            winners.append(dict(job=job,**cfg,runner_up_gap=float(second - cfg['dev_mse']),
                                same_settings_as_fixed=chosen==frozen, native_fixed_prediction_check=pred_err))
        audits.append(dict(job=job, n=len(df), original_selected_inner_mse_diff=err,
                           inner_grid_size=len(table), predictions_sha256=digest))
        pred_files[job] = digest
    pd.DataFrame(winners).to_csv(args.output/'choices.csv',index=False)
    pd.DataFrame(audits).to_csv(args.output/'numerical_checks.csv',index=False)
    seal = dict(jobs=len(JOBS), arm_selection_count=len(winners), inner_candidates=len(JOBS)*36*2,
                prediction_rows=sum(a['n'] for a in audits),
                originally_selected_sync_inner_mse_max_abs=max(a['original_selected_inner_mse_diff'] for a in audits),
                choice_counts=pd.DataFrame(winners).groupby(['arm','we','wd','alpha']).size().rename('jobs').reset_index().to_dict('records'),
                prediction_hashes=pred_files, sha256_choices=sha(args.output/'choices.csv'))
    (args.output/'sealed_predictions.json').write_text(json.dumps(seal,indent=2)+'\n')
    print({k:v for k,v in seal.items() if k not in ('prediction_hashes',)})


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',required=True,type=Path)
    ap.add_argument('--prepared',required=True,type=Path)
    ap.add_argument('--primary',type=Path,help='independently implemented fixed-primary predictions')
    main(ap.parse_args())
