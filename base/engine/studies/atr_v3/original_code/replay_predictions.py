#!/usr/bin/env python3
"""Recreate saved ATR predictions without training labels or outcome targets.

Examples:
  python code/replay_predictions.py --job r0_f0_D1_Y2
  python code/replay_predictions.py --job r0_f0_D1_Y2 --root /path/to/package
  python code/replay_predictions.py --all --threads 1

This verifies the saved model objects, preprocessing, kernels, and prediction
files. It does not refit models, redo model selection, or score target outcomes.
"""
from pathlib import Path
import argparse
import hashlib
import importlib
import json
import pickle
import sys
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor  # Load OpenMP before setting thread limits.
from threadpoolctl import threadpool_limits


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda:f.read(8*1024*1024),b''):
            h.update(part)
    return h.hexdigest()


def replay_job(root, job_name, core, output_dir, write_predictions=False):
    start=time.time();job=root/'results'/job_name
    completion=json.loads((job/'completion.json').read_text())
    file_hashes={}
    for name,key in [('fitted_models.pkl','fitted_models_sha256'),
                     ('outer_predictions.csv','predictions_sha256'),
                     ('all_inner_trials.csv','all_inner_trials_sha256'),
                     ('selected_configs.json','selected_configs_sha256')]:
        observed=sha(job/name)
        if observed != completion[key]:
            raise ValueError(f'Completed artifact hash mismatch: {job_name}/{name}')
        file_hashes[name]=observed
    for name,expected in completion['source_code_sha256'].items():
        if sha(root/'code'/name) != expected:
            raise ValueError(f'Code differs from completed job: {name}. Restore its recorded version before exact replay.')
    with (job/'fitted_models.pkl').open('rb') as f:
        bundle=pickle.load(f)
    features=pd.read_csv(root/'data/eligible_features.csv')
    if any(c in features for c in ['rep1_target','rep2_target']):
        raise ValueError('Feature file unexpectedly contains target columns.')
    rows=features.set_index('row_id').loc[bundle['row_ids']].reset_index()
    if not np.array_equal(rows.row_id.to_numpy(),bundle['row_ids']):
        raise ValueError('Stored row order was not recovered.')
    saved=pd.read_csv(job/'outer_predictions.csv')
    if saved.duplicated(['model','row_id']).any():
        raise ValueError('Duplicate model/pair prediction.')
    if set(saved.model) != set(bundle['models']):
        raise ValueError('Prediction model names differ from saved estimators.')
    fit_row_ids=set(rows.iloc[bundle['fit_indices']].row_id)
    if fit_row_ids & set(saved.row_id):
        raise ValueError('An outer prediction belongs to the saved training set.')
    pos={int(v):i for i,v in enumerate(rows.row_id)}
    bank=core.FeatureBank(root/'data',rows,bundle['fit_indices'],bundle['rep'],
                          seed=bundle['seed'],state=bundle['preprocessing'])
    draw=core.natural_features(rows,bundle['rep'])
    prediction_cache={};checks=[];written=[];expected_outer_ids=None
    for name,obj in bundle['models'].items():
        family=obj['cfg']['family'];identity=id(obj)
        if identity not in prediction_cache:
            if family=='natural':
                prediction=draw[:,8]
            elif family=='calibrated_natural':
                prediction=obj['estimator'].predict(draw[:,8,None])
            elif family=='D_HGB':
                prediction=obj['estimator'].predict(draw)
            else:
                prediction=core.replay_kernel_model(bank,obj)
            prediction_cache[identity]=prediction
        prediction=prediction_cache[identity]
        s=saved[saved.model.eq(name)].copy()
        if expected_outer_ids is None:expected_outer_ids=set(s.row_id)
        if set(s.row_id) != expected_outer_ids:
            raise ValueError(f'Different outer pairs for {name}.')
        loc=np.array([pos[int(v)] for v in s.row_id],dtype=int)
        error=float(np.max(abs(prediction[loc]-s.prediction.to_numpy())))
        record={'model':name,'family':family,'n_outer_predictions':len(s),
                'max_abs_saved_vs_replay':error}
        if not np.isfinite(error) or error >= 2e-7:
            raise ValueError(('saved_prediction_replay',record))
        if name in ['additive','joint','PaD']:
            swapped=core.replay_kernel_model(bank,obj,swap_query=True)
            record['swap_max_abs']=float(np.max(abs(swapped-prediction)))
            if record['swap_max_abs'] >= 2e-7:
                raise ValueError(('swap_invariance',record))
        checks.append(record)
        if write_predictions:
            s['prediction']=prediction[loc];written.append(s)
    output_dir.mkdir(parents=True,exist_ok=True)
    if write_predictions:
        pd.concat(written,ignore_index=True).to_csv(output_dir/(job_name+'_replayed_predictions.csv'),index=False)
    result={
        'job':job_name,'passed':True,'target_files_opened':False,
        'training_label_files_opened':False,'model_refitting_performed':False,
        'package_root':str(root),'n_models':len(checks),'n_outer_pairs':len(expected_outer_ids),
        'max_abs_saved_vs_replay':max(x['max_abs_saved_vs_replay'] for x in checks),
        'max_swap_abs':max(x.get('swap_max_abs',0.) for x in checks),
        'model_checks':checks,'verified_artifact_sha256':file_hashes,
        'fitting_code_sha256':completion['source_code_sha256'],
        'replay_script_sha256':sha(__file__),
        'data_sha256':{n:sha(root/'data'/n) for n in ['eligible_features.csv','gene_expression.npz','gene_quality.csv']},
        'files_read':[
            'results/JOB/completion.json','results/JOB/fitted_models.pkl',
            'results/JOB/outer_predictions.csv','results/JOB/all_inner_trials.csv (hash only)',
            'results/JOB/selected_configs.json (hash only)',
            'data/eligible_features.csv','data/gene_expression.npz','data/gene_quality.csv',
            'code/atr_core.py (import and hash)','code/run_job.py (hash only)'],
        'elapsed_seconds':time.time()-start,
        'interpretation':'Computational replay of stored predictors; no target scoring and no new biological observations.'}
    (output_dir/(job_name+'_replay_audit.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    jobs=p.add_mutually_exclusive_group(required=True)
    jobs.add_argument('--job',help='One completed job directory name, for example r0_f0_D1_Y2.')
    jobs.add_argument('--all',action='store_true',help='Replay all completed jobs sequentially; can take substantial time.')
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--output-dir',type=Path)
    p.add_argument('--write-predictions',action='store_true')
    args=p.parse_args();root=args.root.resolve()
    if args.threads<1:p.error('--threads must be positive')
    if args.job and (Path(args.job).name != args.job or args.job in ['.','..']):
        p.error('--job must be one directory name under ROOT/results')
    names=[args.job] if args.job else sorted(f.parent.name for f in (root/'results').glob('*/completion.json'))
    if not names:p.error('No completed jobs found')
    sys.path.insert(0,str(root/'code'))
    core=importlib.import_module('atr_core')
    if Path(core.__file__).resolve() != root/'code/atr_core.py':
        raise RuntimeError('An unexpected atr_core module was imported.')
    output=args.output_dir.resolve() if args.output_dir else root/'audit/prediction_replays'
    with threadpool_limits(limits=args.threads):
        for name in names:
            result=replay_job(root,name,core,output,args.write_predictions)
            print(json.dumps({k:result[k] for k in ['job','passed','n_models','n_outer_pairs',
                                                  'max_abs_saved_vs_replay','max_swap_abs','elapsed_seconds']},indent=2),flush=True)


if __name__=='__main__':main()
