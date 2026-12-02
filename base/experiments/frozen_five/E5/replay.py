"""Refit the Hsp12 experiments and compare every reported table with frozen evidence."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor

import pandas as pd


HERE = Path(__file__).resolve().parent


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def prepare_engine(root, destination):
    """Restore only the Hsp12 native sources and frozen data, in the output folder."""
    source = root / 'engine'
    spec = json.loads((source / 'manifest/package_payload.json').read_text())
    archive = source / spec['archive']
    if sha(archive) != spec['sha256']:
        raise ValueError('The shared native source archive differs from the release.')
    needed = {}
    for entry in spec['files']:
        name = entry['path']
        if name in ('studies/gb37/study_paths.py', 'studies/gb37/replay.py') or name.startswith(
            ('studies/gb37/hsp12_36/', 'studies/gb37/hsp12_56/', 'studies/gb37/hsp12_144/')
        ):
            needed[name] = entry
    if not needed:
        raise ValueError('Missing native Hsp12 study entries in package manifest.')
    with tarfile.open(archive, 'r:xz') as packed:
        for name, record in needed.items():
            member = packed.getmember(name)
            target = destination / name
            if not member.isfile() or not target.resolve().is_relative_to(destination):
                raise ValueError(name)
            target.parent.mkdir(exist_ok=True, parents=True)
            with packed.extractfile(member) as src, target.open('wb') as dst:
                shutil.copyfileobj(src, dst)
            if sha(target) != record['sha256']:
                raise ValueError('Source hash mismatch: ' + name)
    # The native v11 restore step expands these three byte-identical shared inputs.
    # Verify both the canonical inputs above and the destination hashes from PAPER_SHA256SUMS.
    paper_hashes = {}
    for line in (source / 'PAPER_SHA256SUMS').read_text().splitlines():
        checksum, name = line.split(maxsplit=1)
        paper_hashes[name.lstrip('*')] = checksum
    for panel, filename in [('hsp12_36', 'train.csv'), ('hsp12_144', 'phenotypes.csv'),
                            ('hsp12_144', 'expression.npz')]:
        canonical = destination / 'studies/gb37/hsp12_56/inputs' / filename
        alias = Path('studies/gb37') / panel / 'inputs' / filename
        if sha(canonical) != paper_hashes[alias.as_posix()]:
            raise ValueError('Shared native input does not match ' + alias.as_posix())
        shutil.copyfile(canonical, destination / alias)
    shutil.copytree(source / 'studies/v38', destination / 'studies/v38')
    return destination


def run(script, *args, log, env):
    with log.open('w') as stream:
        command = [sys.executable, '-B', str(HERE / script), *map(str, args)]
        try:
            subprocess.run(command, check=True, stdout=stream, stderr=subprocess.STDOUT, env=env)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f'{script} failed. See {log}') from exc


def compare_tables(output):
    """Check exact parsed cells and record whether the uncompressed CSV bytes also match."""
    tables = []
    for old in sorted((HERE / 'reference').rglob('*.csv*')):
        rel = old.relative_to(HERE / 'reference')
        new = output / rel
        opener = gzip.open if old.suffix == '.gz' else open
        with opener(old, 'rb') as a, opener(new, 'rb') as b:
            bytes_equal = a.read() == b.read()
        expected = pd.read_csv(old, float_precision='round_trip')
        actual = pd.read_csv(new, float_precision='round_trip')
        pd.testing.assert_frame_equal(actual, expected, check_exact=True)
        tables.append({'table': rel.as_posix(), 'rows': len(actual), 'columns': len(actual.columns),
                       'exact_cells': True, 'exact_csv_bytes': bytes_equal})
    return tables


def main():
    if not __debug__ or os.getenv('PYTHONOPTIMIZE'):
        raise RuntimeError('Replay requires enabled scientific assertions.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path, help='A new output directory')
    parser.add_argument('--root', type=Path, default=HERE.parents[2], help='Unpacked PaD repository root')
    args = parser.parse_args()
    root = args.root.resolve()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    logs = out / 'logs'
    logs.mkdir()
    engine = prepare_engine(root, out / 'shared_engine')
    work = out / 'native_fits'
    history = out / 'history_fits'
    transfer = out / 'transfer'
    early = out / 'subexperiment'
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    def call(script, *args):
        run(script, *args, log=logs / (Path(script).stem + '.log'), env=env)
    with ThreadPoolExecutor(max_workers=2) as pool:
        native = pool.submit(call, 'run.py', '--engine', engine, '--out', work)
        past = pool.submit(call, 'rerun_history.py', '--hsp-audit', HERE / 'audit',
                           '--proxy-audit', HERE / 'proxy', '--out', history)
        call('transfer.py', '--engine', engine, '--hsp-audit', HERE / 'audit', '--out', transfer)
        native.result()
        past.result()
    call('score.py', '--work', work, '--transfer', transfer, '--out', transfer)
    call('early_switch.py', '--work', work, '--out', early)
    call('score_subexperiment.py', '--work', work, '--out', early)
    call('collect.py', '--work', work, '--history-work', history, '--proxy-audit', HERE / 'proxy', '--out', out)
    tables = compare_tables(out)
    for name in ('transfer/prediction_lock.json', 'subexperiment/early_gate_lock.json',
                 'native/static_training_isolation.json', 'native/static_conditional_replay.json',
                 'native/proxy524_readout_rebuild.json'):
        expected = json.loads((HERE/'reference'/name).read_text())
        actual = json.loads((out/name).read_text())
        if expected != actual:
            raise ValueError('Recomputed result or prediction seal differs: ' + name)
    report = {'status': 'PASS', 'tables': tables, 'matched_prediction_locks': 2,
              'matched_static_fit_audits': 2, 'checked_proxy_source_reconstruction': True,
              'known_endpoint_forecasts_and_blind_forecasts_scored_separately': True,
              'historical_neural_arm': 'archived per-pair scores',
              'trajectory_proxy_524': 'sealed scores, refitted replicate trajectories and rescored',
              'primary_29_slot_decoder': 'nested model refit plus threshold/rank decoding'}
    (out / 'verification.json').write_text(json.dumps(report, indent=2) + '\n')
    print('PASS: verified', len(tables), 'Hsp12 tables; see', out / 'verification.json')


if __name__ == '__main__':
    main()
