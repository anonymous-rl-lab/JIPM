"""Standalone verifier, preprocessing, source refit and measured-outcome replay for PARPi."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

BASE = Path(__file__).resolve().parent
SHARED = BASE.parents[2] / 'base'
SCRIPTS = BASE / 'parpi_ready'
GATE = BASE / 'evidence/atr_gate/gate.json'


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def verify():
    m = BASE / 'MANIFEST.sha256'
    checked = 0
    for line in m.read_text().splitlines():
        expected, rel = line.split('  ', 1)
        f = BASE / rel
        if not f.is_file() or sha(f) != expected:
            raise ValueError(f'Missing or different file: {rel}')
        checked += 1
    print(f'Passed {checked} archived file checks.')


def native(work):
    """Restore native source layout without duplicating shared RNA in the package."""
    out = work / 'materialized'
    for year in (2022, 2023):
        src = BASE / f'data/original/{year}/data'
        dest = out / str(year) / 'data'
        dest.mkdir(parents=True, exist_ok=True)
        for p in [*src.iterdir(), *(BASE / 'data/shared').iterdir()]:
            q = dest / p.name
            if q.exists():
                if sha(q) != sha(p):
                    raise ValueError(f'Existing materialized file differs: {q}')
                continue
            # Run directories may be edited independently of the released inputs.
            shutil.copyfile(p, q)
    return out


def run(script, *args, stdout=None):
    cmd = [sys.executable, str(SCRIPTS / script), *map(str, args)]
    env = dict(os.environ)
    for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):
        env[name] = '1'
    subprocess.run(cmd, check=True, env=env, stdout=stdout)


def verify_preflight(work):
    root = native(work)
    dst = work / 'observed_preflight.json'
    with dst.open('w') as out:
        run('preflight.py', '--original', root, '--matched', BASE/'data/matched',
            '--release', SHARED, stdout=out)
    if json.loads(dst.read_text()) != json.loads((SCRIPTS / 'inventory.json').read_text()):
        raise ValueError('Predictor preflight differed from the locked PARPi input inventory')
    print('Predictor-only folds, coordinate order and source SHA256s match.')
    return root


def score(seal, out):
    run('score_transfer.py', '--gate',GATE, '--seal',seal, '--targets',BASE/'data/targets', '--out',out)


def compare(file1, file2, *, atol, rtol):
    import numpy as np
    import pandas as pd
    f1 = pd.read_csv(file1, float_precision='round_trip')
    f2 = pd.read_csv(file2, float_precision='round_trip')
    if f1.shape != f2.shape or list(f1.columns)!=list(f2.columns):
        raise ValueError(f'Shape or column order mismatch: {file1}')
    for c in f1:
        if pd.api.types.is_float_dtype(f1[c]):
            np.testing.assert_allclose(f1[c], f2[c], atol=atol, rtol=rtol, equal_nan=False, err_msg=c)
        elif not np.array_equal(f1[c].to_numpy(), f2[c].to_numpy()):
            raise ValueError(f'Identities or categorical/ integer values differ: {file1}: {c}')
    print(f'{file1.name}: {len(f1):,} rows numerically matched.')


def validate_scoring(fresh, exact=True):
    stored = BASE/'observed/results'
    for f in ('pair_ledger.csv.gz','summary.csv','top_changes.csv'):
        if not exact:
            compare(stored/f, fresh/f, atol=1e-7, rtol=1e-7)
        elif sha(stored/f) != sha(fresh/f):
            raise ValueError(f'Target-rescored output bytes differ: {f}')
        else:
            print(f'Byte-identical rescored file: {f}')
    if exact and json.loads((stored/'score_receipt.json').read_text()) != json.loads((fresh/'score_receipt.json').read_text()):
        raise ValueError('Scoring provenance differs')
    if not exact:
        a=json.loads((stored/'score_receipt.json').read_text());b=json.loads((fresh/'score_receipt.json').read_text())
        for key in ('all_four_cells_pass','target_sha256','gene_node_draws','rng_seed'):
            if a[key]!=b[key]:
                raise ValueError(f'Refit scoring provenance differs at {key}')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode',choices=('verify','preflight','replay','reseal','refit','audit'))
    ap.add_argument('--work',type=Path,help='Fresh or empty output folder; omitted for temporary outputs')
    ap.add_argument('--workers',type=int,default=1,help='Independent training jobs in parallel (default 1)')
    args=ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from materialize import restore_parpi
    restore_parpi()
    if args.work and args.work.exists() and any(args.work.iterdir()):
        raise ValueError('Choose a new or empty --work directory')
    if args.work:
        args.work.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='jipm-parpi-') as tmp:
        work=args.work.resolve() if args.work else Path(tmp)
        verify()
        if args.mode=='verify':
            return
        if args.mode=='preflight':
            verify_preflight(work)
            return
        if args.mode=='replay':
            score(BASE/'observed/seal', work/'score')
            validate_scoring(work/'score')
            return
        if args.mode=='audit':
            root=native(work)
            for yr in (2022,2023):
                source=BASE/f'data/targets/{yr}/scoring_targets/test_targets.csv'
                dest=root/str(yr)/'scoring_targets'/source.name
                dest.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(source,dest)
            run('verify_parpi.py','--run',BASE/'observed','--original',root,
                '--results',BASE/'observed/results','--out',work/'independent_audit.json')
            return
        if args.mode=='reseal':
            sys.path.insert(0,str(SCRIPTS))
            from run_transfer import seal
            root=native(work)
            dst=work/'fit'
            src=BASE/'observed/seeds'
            shutil.copytree(src,dst/'seeds',copy_function=shutil.copyfile)
            r=seal(root,dst,GATE)
            ref=json.loads((BASE/'observed/seal/prediction_seal.json').read_text())
            for key in ('sha256','seed_files_sha256','memberships','rows','gate_sha256'):
                if r[key]!=ref[key]:
                    raise ValueError(f'Prediction reconstruction differs: {key}')
            print('Rebuilt sealed predictions and groups from all 12 stored seed fits, byte-identical.')
            return
        root=verify_preflight(work)
        run('run_transfer.py','--gate',GATE,'--original',root,'--matched',BASE/'data/matched',
            '--release',SHARED,'--out',work/'fit','--workers',args.workers)
        compare(BASE/'observed/seal/predictions.csv.gz',work/'fit/seal/predictions.csv.gz',atol=1e-7,rtol=1e-7)
        score(work/'fit/seal',work/'score')
        validate_scoring(work/'score',exact=False)


if __name__=='__main__':
    main()
