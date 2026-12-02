"""Rebuild frozen predictions and evaluate them against the original study panel."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parent
ENV = dict(os.environ, OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')


def sha(path, ungzip=False):
    digest = hashlib.sha256()
    reader = gzip.open if ungzip and path.suffix == '.gz' else open
    with reader(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def run_step(script, *args):
    subprocess.run([sys.executable, str(script), *(str(a) for a in args)], check=True, env=ENV)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prior', required=True, type=Path, help='materialized partner source directory')
    parser.add_argument('--switch', required=True, type=Path, help='materialized switch source directory')
    parser.add_argument('--out', required=True, type=Path, help='new empty directory for replay')
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error('--out must be an empty directory')
    source = args.prior.resolve()
    fixed = args.switch.resolve()
    source_inputs = source/'inputs'
    inputs = fixed/'inputs'
    evaluations = out/'evaluations'
    with zipfile.ZipFile(inputs/'nomination_panel.zip') as panel:
        for year in (2022, 2023):
            truth = out/'training_truth'/f'truth_{year}.csv.gz'
            truth.parent.mkdir(parents=True, exist_ok=True)
            truth.write_bytes(panel.read(f'jipm_top3/inputs/{truth.name}'))
            run_step(ROOT/'models/listwise/train.py', '--source',year,'--inputs',inputs,
                     '--truth',truth,'--protocol',ROOT/'models/listwise/PROTOCOL.md',
                     '--out',out/'models/listwise')
    run_step(ROOT/'models/neighbor/train.py','--source',source_inputs,'--candidate-dir',inputs,
             '--out',out/'models/neighbor')
    model = out/'models'
    module = ROOT/'models'
    run_step(module/'listwise/merge.py','--inputs',model/'listwise','--out',model/'listwise_merged')
    features = out/'dmso'
    features.mkdir()
    for year in (2022,2023):
        run_step(ROOT/'feature_table.py','unpack',ROOT/'inputs'/f'dmso_{year}.xz',features/f'features_{year}.csv.gz')
    run_step(module/'functional/train.py','--source',source_inputs,'--candidate-dir',inputs,
             '--features',features,'--out',model/'functional')
    run_step(module/'consensus/run.py','--candidates',inputs,'--truth',out/'training_truth',
             '--neighbor',model/'neighbor/candidate_scores.csv.gz',
             '--functional',model/'functional/candidate_scores.csv.gz','--out',model/'consensus')
    nominations=[model/name/'nominations.csv' for name in ['listwise_merged','neighbor','functional','consensus']]
    run_step(module/'guard/apply.py','--inputs',inputs,'--noms',*nominations,'--out',model/'guard/nominations.csv')
    nominations.append(model/'guard/nominations.csv')
    expected=json.loads((ROOT/'expected_sha256.json').read_text())
    for stage in ('predictions','metrics'):
        if stage=='metrics':
            run_step(ROOT/'scoring/evaluate.py','--panel',inputs/'nomination_panel.zip',
                     '--base-scores',inputs/'base_candidate_scores.csv.gz','--base-archive',source/'expected/scored_nominations.csv.gz',
                     '--methods',*nominations,'--out',evaluations)
            run_step(ROOT/'scoring/opportunity_split.py',evaluations)
            run_step(module/'guard/ceiling.py','--scores',evaluations/'shortlist_candidate_evidence.csv.gz','--out',evaluations)
            run_step(ROOT/'scoring/frozen_input_manifest.py','--methods',*nominations,'--out',evaluations/'named_input_hashes.csv')
        for name,want in expected[stage].items():
            actual=sha(out/name)
            if actual!=want:
                raise AssertionError(f'{name} differs: expected {want}, got {actual}')
        print(f'{stage}: {len(expected[stage])} output SHA256 checks passed',flush=True)
    with zipfile.ZipFile(inputs/'nomination_panel.zip') as panel:
        orig=out/'original_features'
        orig.mkdir()
        for year in (2022,2023):
            file=f'features_{year}.csv.gz'
            (orig/file).write_bytes(panel.read('jipm_top3/inputs/'+file))
    run_step(module/'listwise/isolation_audit.py','--features',inputs,'--truth',out/'training_truth',
             '--ranker',module/'listwise/train.py','--protocol',module/'listwise/PROTOCOL.md',
             '--merge',module/'listwise/merge.py','--expected',model/'listwise',
             '--original-merged',model/'listwise_merged','--original',orig,'--registry',source_inputs,
             '--out',out/'source_isolation_replay.json')
    if sha(out/'source_isolation_replay.json')!=expected['source_isolation_sha256']:
        raise AssertionError('Independent source-isolation replay differs')
    print('Source-isolated replay and input-repeat masking passed',flush=True)
    run_step(ROOT/'workbook.py','--scores',evaluations,'--out',out/'JIPM_PARPi_Full_Shortlist.xlsx')


if __name__ == '__main__':
    main()
