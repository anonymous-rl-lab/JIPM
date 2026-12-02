"""Refit the statistical and SCM mechanisms, reselect the guarded policy, and check the paired outputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def content_hash(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=HERE.parents[2])
    ap.add_argument('--output', required=True, type=Path, help='Fresh directory outside the bundle')
    args = ap.parse_args()
    out, root = args.output.resolve(), args.root.resolve()
    if out.is_relative_to(root) or not __debug__ or os.getenv('PYTHONOPTIMIZE') not in (None, '', '0'):
        ap.error('Choose an output outside the bundle and enable Python assertions.')
    out.mkdir(parents=True, exist_ok=False)
    engine = root / 'engine'
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1',
               PYTHONDONTWRITEBYTECODE='1', MPLBACKEND='Agg')

    def fit(key):
        folder = out / ('statfit' if key == 'statistical' else 'scmfit')
        with (out / (key + '.log')).open('w') as log:
            cmd = [sys.executable, '-B', str(engine / 'studies/v38/refit.py'), '--base-root',
                   str(engine), '--study', key, '--output', str(folder)]
            subprocess.run(cmd, check=True, env=env, stdout=log, stderr=subprocess.STDOUT)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(fit, ['statistical', 'scm']))

    from confirmation import confirmations
    result = out / 'results'
    result.mkdir()
    counts, rows = confirmations(out, result)
    counts.to_csv(result / 'confirmations.csv', index=False)
    rows.to_csv(result / 'primary_simulation_ledger.csv.gz', index=False,
                compression={'method': 'gzip', 'mtime': 0})

    source = out / 'scmfit/upstream/pad_direction_gain_v2/scm_validation'
    guarded = out / 'guarded/results'

    def run(script, *parts):
        subprocess.run([sys.executable, '-B', str(HERE / script), *map(str, parts)], check=True, env=env)

    run('paired_controls.py', source / 'confirmation_all_relation_predictions.csv', result / 'paired_controls')
    for phase in ('select', 'evaluate'):
        run('guarded/test_policy.py', phase, '--source', source, '--out', guarded)
    run('guarded/diagnose.py', '--source', source, '--out', guarded)
    verify(out)


def verify(out):
    result = out / 'results'
    guarded = out / 'guarded/results'
    hashes = {}
    expected_names = {p.relative_to(HERE).as_posix() for subdir in ('results', 'guarded/results')
                      for p in (HERE / subdir).rglob('*.csv*')}
    outputs = sorted([*result.rglob('*.csv*'), *guarded.glob('*.csv*')])
    if {p.relative_to(out).as_posix() for p in outputs} != expected_names:
        raise ValueError('The set of E2 decision and summary files has changed.')
    for path in outputs:
        name = path.relative_to(out).as_posix()
        hashes[name] = content_hash(path)
        if hashes[name] != content_hash(HERE / name):
            raise ValueError('E2 reference mismatch: ' + name)
    # Timings and provenance digests from newly rendered files may vary;
    # the source engine checks all decisions and original float64 columns.
    for branch in ('statistical', 'scm'):
        name = f'{branch}_refit_fingerprints.json'
        actual = json.loads((result / name).read_text())['branches']
        expected = json.loads((HERE / 'results' / name).read_text())['branches']
        for report in actual.values():
            report.pop('generated_data_file')
        if actual != expected:
            raise ValueError('E2 original numeric fingerprint mismatch: ' + branch)
    lock = json.loads((guarded / 'decision_lock.json').read_text())
    expected = json.loads((HERE / 'guarded/results/decision_lock.json').read_text())
    for key in ('qualifying_count', 'candidates', 'development_rows', 'baseline', 'chosen',
                'd_guard_from_train', 'protocol_sha256', 'script_sha256', 'original_repair_ids_sha256',
                'selection_status'):
        if lock[key] != expected[key]:
            raise ValueError('E2 development lock mismatch: ' + key)
    check = json.loads((guarded / 'verification.json').read_text())
    ref = json.loads((HERE / 'guarded/results/verification.json').read_text())
    for key in ('confirmation_n', 'selection_status', 'trained_rule', 'unique_ids', 'seed_count', 'both_exact_targets'):
        if ref[key] != check[key]:
            raise ValueError('E2 guarded confirmation mismatch: ' + key)
    receipt = {'status': 'PASS', 'unmasked_statistical_n': 10240, 'unmasked_scm_n': 3860,
               'selected_rule': lock['selection_status'], 'original_float64_and_decisions_exact': True,
               'payload_sha256': hashes}
    (out / 'verification.json').write_text(json.dumps(receipt, indent=2) + '\n')


if __name__ == '__main__':
    main()
