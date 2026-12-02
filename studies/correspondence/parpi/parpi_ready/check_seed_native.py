"""Independent native dense Nyström/ridge and collapsed-landmark prediction audit (one fixed seed)."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits
from parpi_inputs import read_training, verify_gate


def run(args):
    verify_gate(args.gate)
    code=args.release/'engine/studies/parpi_optimization_v2/code'
    sys.path[:0]=[str(code/'vendor'),str(code)]
    from atr_core import FeatureBank
    from run_kernel import components_subset, fit_compact, predict_chunked
    year,rep,seed=2022,1,20281128
    data,rows,fit,query,y=read_training(args.original,args.matched,args.release,year,rep)
    bank=FeatureBank(data,rows,fit,rep,seed=seed,max_landmarks=1536)
    config={'family':'joint','pca':64,'m':1536,'we':.1,'wd':1.,'alpha':.01}
    native,pars=components_subset(bank,64,.1,1.,1536,fit,chunk=256)
    del native['D'],native['E']
    obj=fit_compact(native,pars,bank,config,y,fit)
    del native
    expected=predict_chunked(bank,obj,query,chunk=256)
    with np.load(args.seed_file,allow_pickle=False) as out:
        ids=out['row_id'][out['is_query']]
        assert np.array_equal(ids,rows.row_id.to_numpy()[query])
        actual=out['pred_sync'][out['is_query']]
    diff=np.abs(expected-actual)
    assert np.max(diff)<1e-7, np.max(diff)
    summary={'year':year,'input_rep':rep,'seed':seed,'pairs':len(diff),
             'query_targets_read':False,'max_absolute_prediction_difference':float(np.max(diff)),
             'mean_absolute_prediction_difference':float(np.mean(diff)),
             'native_solver_residual':float(obj['solver_residual']),
             'native_basis_to_landmark_replay_max_abs':float(obj['basis_to_landmark_replay_max_abs'])}
    args.out.write_text(json.dumps(summary,indent=2)+'\n')
    print(summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['gate','original','matched','release','seed-file','out']:
        p.add_argument('--'+name,type=Path,required=True)
    with threadpool_limits(1):
        run(p.parse_args())
