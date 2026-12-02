"""Regenerate continuous statistical/SCM caches and decoder fits from original code.

Writes only to a fresh output directory. The archived reference and original
scientific source files are never overwritten. Exact original decimal float64
column fingerprints and every retained decision/identity are verified.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time

sys.dont_write_bytecode = True

for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[key] = '1'

import numpy as np
import pandas as pd
import scipy
import sklearn

from compact_io import HERE, ledger, restore_shared, hydrate_upstream, sha


def signs(x):
    a = np.asarray(x)
    return np.where(abs(a) <= 1e-8, 0, np.sign(a)).astype(int)


def decision_columns(name, frame):
    d = frame.copy()
    if name == 'statistical':
        for c in ['P_read_actual','P_read_mean_D_raw','mean_D_raw_score','mean_P_raw_score']:
            d[c + '_sign'] = signs(d[c])
        d['P_read_guard_eligible'] = (d.P_read_actual.abs() >= d.raw_P_read_reference_guard) & (d.P_read_mean_D_raw.abs() >= d.raw_P_read_reference_guard)
    elif name == 'scm':
        d['AJ_policy_eligible'] = d.score_AJ.abs() >= .05
        for c in ['D_read_actual','D_read_mean_P_raw']:
            d['sign_' + c] = signs(d[c])
    return d


def compare(name, path, fingerprints):
    d = pd.read_csv(path, keep_default_na=False, float_precision='round_trip')
    expected = ledger(name)
    decisions = decision_columns(name, d)[expected.columns]
    pd.testing.assert_frame_equal(decisions, expected, check_exact=True, check_dtype=False)
    numeric = []
    for col, info in fingerprints[name]['numeric_columns'].items():
        if col not in d:
            continue  # separate primary-only redundant fingerprint map
        actual = hashlib.sha256(d[col].to_numpy(dtype='<f8').tobytes()).hexdigest()
        numeric.append({'column':col, 'match':actual == info['sha256_float64_le'],
            'actual_sha256_float64_le':actual, 'expected_sha256_float64_le':info['sha256_float64_le']})
    identities = {}
    if name == 'statistical':
        identities['source_final_same_operation_max_error'] = float(abs((d.AJ_v2_score-d.mean_D_raw_score)-(d.P_read_actual-d.P_read_mean_D_raw)).max())
    if name == 'paths':
        identities['path_sum_max_error'] = float(abs(d.full_actual-d.P_read_actual-d.D_read_actual).max())
        identities['same_operation_increment_max_error'] = float(abs((d.full_actual-d.full_mean_P_raw)-(d.D_read_actual-d.D_read_mean_P_raw)).max())
    assert all(v < 1e-10 for v in identities.values()), identities
    return {'rows':len(d), 'original_column_count':len(d.columns), 'all_decisions_exact':True,
        'retained_decision_columns':len(expected.columns), 'numeric_columns':numeric,
        'all_numeric_fingerprints_exact':all(r['match'] for r in numeric),
        'continuous_identity_errors':identities, 'generated_data_file':str(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='Fresh directory, must not already exist.')
    parser.add_argument('--study', choices=['all','statistical','scm','decoder'], default='all')
    parser.add_argument('--base-root', type=Path, help='Hydrated base repo; automatic at ../../ from studies/v38.')
    parser.add_argument('--prepare-only', action='store_true', help='Restore readable original source/inputs without fitting.')
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f'Choose a fresh output directory: {output}')
    manifest = HERE / 'MANIFEST.json'
    if manifest.exists():
        for item in json.loads(manifest.read_text())['files']:
            assert sha(HERE / item['path']) == item['sha256'], item['path']
    output.mkdir(parents=True)
    source = hydrate_upstream(output)
    if args.study in ('all','decoder'):
        restore_shared(output, args.base_root, prefix='upstream/')
    if args.prepare_only:
        print(json.dumps({'status':'PREPARED', 'source':str(source), 'model_training_performed':False}))
        return
    fingerprints = json.loads((HERE / 'ledgers/NUMERIC_CACHE_FINGERPRINTS.json').read_text())
    stages = []
    start = time.perf_counter()

    def run(label, arguments):
        tick = time.perf_counter()
        log = output / (label + '.log')
        with log.open('w') as stream:
            subprocess.run([sys.executable, *map(str, arguments)], cwd=source, check=True,
                           stdout=stream, stderr=subprocess.STDOUT)
        stages.append({'stage':label, 'elapsed_seconds':time.perf_counter()-tick, 'log':log.name,
                       'arguments':list(map(str, arguments))})
        print(json.dumps({'stage':label, 'status':'PASS', 'elapsed_seconds':stages[-1]['elapsed_seconds']}), flush=True)

    branches = {}
    if args.study in ('all','statistical'):
        run('statistical_confirmation', ['pad_direction_gain_v2/run_direction_gain.py','confirm'])
        branches['statistical'] = compare('statistical', source / 'pad_direction_gain_v2/confirmation/all_relation_predictions.csv.gz', fingerprints)
    if args.study in ('all','scm'):
        run('scm_development', ['pad_direction_gain_v2/kernel_dev/run_mechanistic_validation.py','development'])
        run('scm_confirmation', ['pad_direction_gain_v2/kernel_dev/run_mechanistic_validation.py','confirmation'])
        branches['scm'] = compare('scm', source / 'pad_direction_gain_v2/scm_validation/confirmation_all_relation_predictions.csv', fingerprints)
        run('scm_path_protocol', ['pad_paper_v38/analysis/scm_joint_audit/run_scm_joint_audit.py','protocol'])
        run('scm_path_audit', ['pad_paper_v38/analysis/scm_joint_audit/run_scm_joint_audit.py','analyze'])
        branches['paths'] = compare('paths', source / 'pad_paper_v38/analysis/scm_joint_audit/confirmation_relation_probes.csv', fingerprints)
    if args.study in ('all','decoder'):
        run('decoder_nested_refit', ['pad_decoder_upgrade_v1/reproduce.py','--out',output / 'decoder_refit'])
        # The unchanged reproduce.py checks all original input seals, fits all
        # nested scores, and checks metric/paired tables against exact originals.
        branches['decoder'] = {'status':'PASS', 'original_reproduce_checks_passed':True,
            'mode':'all nested prediction fits and all decoder decisions regenerated',
            'metrics':str(output / 'decoder_refit/results/metrics.csv'),
            'paired_summary':str(output / 'decoder_refit/results/paired_summary.csv')}
    exact = all(v.get('all_numeric_fingerprints_exact',True) for v in branches.values())
    report = {'status':'PASS' if exact else 'FLOAT64_FINGERPRINT_MISMATCH',
        'stage':'unchanged original source refit and inference', 'study':args.study,
        'elapsed_seconds':time.perf_counter()-start,
        'environment':{'python':platform.python_version(), 'numpy':np.__version__, 'pandas':pd.__version__,
                       'scipy':scipy.__version__, 'scikit_learn':sklearn.__version__},
        'stages':stages, 'branches':branches,
        'note':'Source seals are retained. New timestamps/provenance hashes in regenerated runs differ by design; numeric verification uses all original parsed float64 columns and exact all-row decisions. A hash mismatch is reported as failure; numerical tolerances are not used to relabel it as exact.'}
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'status':report['status'], 'report':str(output / 'report.json'), 'elapsed_seconds':report['elapsed_seconds']}))
    if not exact:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
