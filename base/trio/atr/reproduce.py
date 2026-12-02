"""Refit all 20 ATR jobs from the measured panel and regenerate and check each result."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import lzma
import os
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
JOB_ENV = {**os.environ, 'OPENBLAS_NUM_THREADS':'1', 'OMP_NUM_THREADS':'1', 'MKL_NUM_THREADS':'1',
           'PYTHONDONTWRITEBYTECODE':'1'}


def prepare(base, dest):
    from compact import expand
    original = base/'engine/studies/atr_v3'
    sys.path.insert(0, str(original))
    from codec import Ledger
    ledger = Ledger(original)
    ledger.restore_small_inputs(dest)
    recorded = json.loads(ledger.meta['texts']['data/source_metadata/source_manifest.json'])['prepared_files']
    packed = HERE/'data'
    if json.loads((packed/'rna_source.json').read_text())['original_npz_sha256'] != recorded['gene_expression.npz']['sha256']:
        raise ValueError('RNA parent archive differs from the published source')
    table = lzma.decompress((packed/'eligible_features.csv.xz').read_bytes())
    if sha256(table).hexdigest() != recorded['eligible_features.csv']['sha256']:
        raise ValueError('ATR phenotype input differs from the published source')
    eligible = dest/'data/eligible_features.csv'
    eligible.write_bytes(table)
    expand(packed, dest/'data/gene_expression.npz', dest/'protocol/splits', eligible)
    jobs = []
    for job, rows in ledger.iter_predictions():
        if job['kind'] != 'repeated_cv':
            continue
        name = job['name']
        folder = dest/'results'/name
        folder.mkdir(parents=True, exist_ok=True)
        member = f'results/{name}/selected_configs.json'
        (folder/'selected_configs.json').write_bytes(ledger.check(member, ledger.meta['texts'][member].encode()))
        rows[rows.model.isin(['PaD','additive'])].to_csv(folder/'outer_predictions.csv', index=False, float_format='%.17g')
        jobs.append(name)
    if len(set(jobs)) != 20:
        raise ValueError('Incomplete ATR outer fit list')
    return sorted(jobs)


def execute(script,*arguments):
    subprocess.run([sys.executable,'-B',str(HERE/script),*map(str,arguments)],env=JOB_ENV,check=True)


def run(base, output, workers=1):
    base, output = Path(base).resolve(), Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError('ATR output must be empty or new')
    output.mkdir(parents=True,exist_ok=True)
    source, fits = output/'prepared', output/'fits'
    execute('reproduce.py','--base',base,'--output',source,'--prepare-only')
    jobs = sorted(item.name for item in (source/'results').glob('r*_f*_D*_Y*'))
    if len(jobs) != 20:
        raise ValueError('Incomplete set of prepared folds')
    def fit(job):
        execute('fit.py','--source',source,'--output',fits,'--threads',2,job)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(fit,jobs))
    results = output/'results'
    execute('score.py','--source',source,'--fits',fits,'--published',
            base/'references/ATR_v3/scoring/paired_gain_bootstrap.csv',
            '--out',results/'summary.csv')
    execute('check.py','--output',output)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,choices=range(1,9),default=1,help='parallel outer fits; each uses the original two BLAS threads')
    parser.add_argument('--prepare-only', action='store_true', help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.prepare_only:
        prepare(args.base.resolve(), args.output.resolve())
    else:
        run(args.base,args.output,args.workers)


if __name__ == '__main__':
    main()
