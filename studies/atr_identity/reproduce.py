"""Replay or refit the ATR gene-identity study from the combined release."""
import argparse
from hashlib import sha256
import gzip
from importlib.util import module_from_spec, spec_from_file_location
import json
import lzma
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
MAPS = [f'perm{i:02d}' for i in range(1, 6)]
PRED = 'predictions.csv.gz'
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1', BLIS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', MALLOC_ARENA_MAX='1')


def sha(path):
    with path.open('rb') as stream:
        return sha256(stream.read()).hexdigest()


def run(*args):
    subprocess.run([sys.executable, '-B', *map(str,args)], env=ENV, check=True)


def as_module(path):
    spec = spec_from_file_location(path.stem, path)
    result = module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def locate_root(root):
    roots = [root.resolve()] if root else HERE.parents
    for candidate in roots:
        if (candidate/'base/trio/atr/reproduce.py').is_file() and (candidate/'studies/correspondence/atr').is_dir():
            return candidate
    raise FileNotFoundError('Expected base/trio/atr and studies/correspondence/atr under --base-root.')


def prepare(root, work):
    base = root/'base'
    prepared = work/'prepared'
    run(base/'trio/atr/reproduce.py','--base',base,'--output',prepared,'--prepare-only')
    return root/'studies/correspondence/atr', prepared


def observed_data(study, output):
    # Rebuild S15's original 63,000 target rows using its own data checks and float parser.
    original = as_module(study/'analysis/score_alignment.py')
    jobs = sorted((study/'engine/fits').glob('*/'+PRED))
    design = original.read_design(jobs, study/'probe/results/moderator_oof.csv.gz')
    data = original.score_observations(design, study/'evidence/all_targets_FOR_SCORING.csv')
    baseline = output/'all_oof.csv.gz'
    original.write_frame(data, baseline)
    expected = json.loads((HERE/'reference/scoring_receipt.json').read_text())['evaluation_baseline_sha256']
    # Encoded gzip headers may vary between platforms. The scoring routines check all numeric rows.
    print('Original compressed evaluation file matched:', sha(baseline) == expected, flush=True)
    return baseline


def restore_forecasts(original, fits):
    import numpy as np
    import pandas as pd
    records = json.loads(lzma.decompress((HERE/'sealed/fit_records.json.xz').read_bytes()))
    with np.load(HERE/'sealed/held_out_predictions.npz', allow_pickle=False) as packed:
        forecasts = packed['forecast']
        assert forecasts.shape == (5,20,3150,2) and forecasts.dtype == np.float64
        jobs = packed['job'].tolist()
        assert len(set(jobs)) == 20 and packed['mapping'].tolist() == MAPS and packed['arms'].tolist() == ['sync','independent']
        for j, job in enumerate(jobs):
            original_frame = pd.read_csv(original/job/PRED, float_precision='round_trip')
            for k, mapping in enumerate(MAPS):
                target = fits/mapping/job
                target.mkdir(parents=True)
                ref = records[f'{mapping}/{job}']
                for filename in ['inner_grid.csv','training_complete.json','selected.json','map_receipt.json']:
                    (target/filename).write_bytes(ref[filename].encode())
                reconstructed = original_frame.copy()
                reconstructed[['pred_sync','pred_independent']] = forecasts[k,j]
                reconstructed.to_csv(target/PRED, index=False, compression={'method':'gzip', 'mtime':0})
                with gzip.open(target/PRED, 'rb') as stream:
                    if sha256(stream.read()).hexdigest() != ref['plain_csv_sha256']:
                        raise ValueError(f'Original prediction CSV mismatch for {mapping}/{job}')
    print('Restored 630,000 original permuted-arm forecast values and verified each native CSV.', flush=True)


def score(prepared, original, fits, observed, output):
    import numpy as np
    import pandas as pd
    code = HERE/'code'
    output.mkdir(parents=True, exist_ok=True)
    run(code/'verify_budget.py','--prepared',prepared,'--original',original,'--permutations',fits,
        '--maps',HERE/'protocol/atr_rna_maps.csv','--out',output/'budget.json')
    args = [code/'analysis.py','--baseline',observed,'--real-fit',original,'--draws',2000,
            '--published',HERE/'reference/published_atr_components.csv','--out',output]
    for name in MAPS:
        args += ['--map',f'{name}={fits/name}']
    run(*args)
    run(code/'check_mse.py','--main',output/'mapping_mse.tsv','--observed',observed,
        '--real',original,'--perms',fits,'--output',output/'independent_residuals.json')
    checks = {}
    for name in ['partition_mse.tsv','mapping_mse.tsv','effect_contrasts.tsv']:
        reference = HERE/'reference'/name
        generated = output/name
        a, b = [pd.read_csv(p, sep='\t',float_precision='round_trip') for p in (reference,generated)]
        if a.shape != b.shape or not a.columns.equals(b.columns):
            raise ValueError(f'Changed table layout: {name}')
        for column in a:
            if a[column].dtype.kind in 'fi':
                np.testing.assert_allclose(a[column],b[column],atol=3e-10,rtol=3e-8,equal_nan=True)
            elif not a[column].equals(b[column]):
                raise ValueError(f'Changed table field {name}/{column}')
        checks[name] = {'byte_identical':sha(reference) == sha(generated),'numeric_match':True}
    (output/'reference_check.json').write_text(json.dumps(checks, indent=2)+'\n')
    print('Verified', checks,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['verify','replay','refit','sample'])
    parser.add_argument('--work',type=Path)
    parser.add_argument('--base-root',type=Path)
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--threads',type=int,default=2)
    args = parser.parse_args()
    manifest = json.loads((HERE/'SHA256.json').read_text())
    for name, expected in manifest.items():
        if sha(HERE/name) != expected:
            raise ValueError(f'Package checksum mismatch: {name}')
    if args.mode == 'verify':
        return
    if args.work is None or min(args.threads,args.workers)<1:
        parser.error('Set --work to a new or empty directory, and use positive thread/worker counts.')
    work = args.work.resolve()
    work.mkdir(parents=True,exist_ok=True)
    if any(work.iterdir()):
        parser.error('--work must be new or empty.')
    root = locate_root(args.base_root)
    study, prepared = prepare(root,work)
    runner = HERE/'code/run_permutations.py'
    trainer = study/'fair/fit_sensitivity.py'
    mapping = HERE/'protocol/atr_rna_maps.csv'
    run(HERE/'protocol/lock_maps.py',prepared,'--out',work/'maps')
    for filename in ['atr_rna_maps.csv','atr_rna_map_audit.json']:
        if sha(work/'maps'/filename) != sha(HERE/'protocol'/filename):
            raise ValueError(f'Gene map differed: {filename}')
    run(HERE/'code/verify_features.py','--prepared',prepared,'--runner',runner,'--trainer',trainer,'--maps',mapping,'--out',work/'feature_check.json')
    fits = work/'fits'
    original = study/'fair/out'
    if args.mode == 'refit':
        run(runner,'--source',prepared,'--trainer',trainer,'--maps',mapping,'--out',fits,
            '--workers',args.workers,'--threads',args.threads,'--mappings','real',*MAPS)
        original = fits/'real'
    else:
        restore_forecasts(original, fits)
    if args.mode == 'sample':
        import numpy as np
        import pandas as pd
        mapper = as_module(runner)
        mapper.run_one(('perm01','r0_f0',1,prepared,trainer,mapping,work/'sample_refit',args.threads))
        job = 'perm01/r0_f0_D1_Y2'
        old = fits/job
        new = work/'sample_refit'/job
        a,b = [pd.read_csv(x/PRED,float_precision='round_trip') for x in (old,new)]
        assert a.iloc[:,:-2].equals(b.iloc[:,:-2])
        pred_error = np.abs(a.iloc[:,-2:].to_numpy()-b.iloc[:,-2:].to_numpy()).max()
        old_grid, new_grid = [pd.read_csv(x/'inner_grid.csv') for x in (old,new)]
        grid_error = np.abs(old_grid.dev_mse.to_numpy()-new_grid.dev_mse.to_numpy()).max()
        selected = [json.loads((x/'selected.json').read_text()) for x in (old,new)]
        for arm in ['sync','independent']:
            for field in ['we','wd','alpha']:
                assert selected[0][arm][field] == selected[1][arm][field]
        assert pred_error < 1e-7 and grid_error < 1e-6
        receipt = dict(job=job,grid_max_abs=float(grid_error),forecast_max_abs=float(pred_error),same_hyperparameters=True)
        (work/'sample_validation.json').write_text(json.dumps(receipt,indent=2)+'\n')
        print(receipt)
        return
    observed = observed_data(study,work)
    score(prepared,original,fits,observed,work/'results')


if __name__ == '__main__':
    main()
