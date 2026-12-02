"""Reproduce Fig. 6 and Supplementary Sections S16–S17 nominations from the fixed shortlist inputs."""
import argparse
import hashlib
import json
import lzma
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zlib
from data_files import frozen_gzip
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
RECENT = ROOT / 'recent'
FULL = RECENT / 'full'
YEARS = (2022, 2023)
ENV = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
           MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
FROZEN = json.loads((RECENT / 'input_signatures.json').read_text())
EXPECTED = json.loads((FULL / 'expected_sha256.json').read_text())


def run(script, *args):
    subprocess.run([sys.executable, str(script), *map(str, args)], env=ENV, check=True)


def verify(data, digest, name):
    got = hashlib.sha256(data).hexdigest()
    if got != digest:
        raise ValueError(f'SHA-256 mismatch at {name}: {got} instead of {digest}')


def panel_member(record):
    data = (ROOT / 'early' / record['payload']).read_bytes()
    if record['codec'] == 'gzip_xz':
        enc = zlib.compressobj(record['level'], zlib.DEFLATED, -15)
        body = enc.compress(lzma.decompress(data))
        if record['sync']:
            body += enc.flush(zlib.Z_SYNC_FLUSH)
        data = bytes.fromhex(record['header']) + body + enc.flush() + bytes.fromhex(record['trailer'])
    elif record['codec'] != 'plain':
        raise ValueError(f'Unknown storage format for {record["payload"]}')
    verify(data, record['sha256'], record['payload'])
    return data


def panel_inputs(work):
    prior = work / 'sources' / 'partner'
    switch = work / 'sources' / 'switch'
    inputs = prior / 'inputs'
    inputs.mkdir(parents=True)
    (switch / 'inputs').mkdir(parents=True)
    members = json.loads((ROOT / 'early/panel_members.json').read_text())
    recipe = json.loads((RECENT / 'panel_zip.json').read_text())
    panel = inputs / 'nomination_panel.zip'
    with ZipFile(panel, 'w') as archive:
        for name, fields in recipe.items():
            info = ZipInfo(name, date_time=tuple(fields['time']))
            info.create_system = 3
            info.external_attr = fields['attr']
            data = panel_member(members[name])
            archive.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=9)
            if name.startswith('jipm_top3/inputs/features_'):
                (inputs / Path(name).name).write_bytes(data)
    verify(panel.read_bytes(), FROZEN[panel.name], panel)
    shutil.copyfile(panel, switch / 'inputs' / panel.name)
    single_rel = 'u42/partners/results/inputs/partner_singles.csv'
    (inputs / 'partner_singles.csv').write_bytes(panel_member(members[single_rel]))
    (prior / 'expected/base_prior').mkdir(parents=True)
    shutil.copyfile(RECENT / 'partner/expected/base_prior/seal.json', prior / 'expected/base_prior/seal.json')
    (prior / 'expected/scored_nominations.csv.gz').write_bytes(frozen_gzip('scored_nominations.csv.gz'))
    saved = RECENT / 'switch/inputs/base_candidate_scores.csv.gz'
    verify(saved.read_bytes(), FROZEN[saved.name], saved)
    shutil.copyfile(saved, switch / 'inputs' / saved.name)
    return prior, switch


def refit_reference(prior, switch, work):
    sys.path.insert(0, str(RECENT))
    from training_table import unpack
    inputs = prior / 'inputs'
    ref = work / 'rank_four_reference'
    for year in YEARS:
        path = inputs / f'base_train_{year}.csv.gz'
        unpack(RECENT / 'partner/inputs' / f'base_train_{year}.xz', path)
        verify(path.read_bytes(), FROZEN[path.name], path)
    # features.py verifies the exact model source used to fit the rank-four offset.
    shutil.copytree(RECENT / 'partner/base_prior', prior / 'base_prior')
    fitter = prior / 'base_prior'
    run(fitter / 'train.py', '--train-dir', inputs, '--inputs', inputs,
        '--singles', inputs / 'partner_singles.csv', '--out', ref)
    verify_seal = prior / 'expected/base_prior/seal.json'
    if json.loads((ref / 'seal.json').read_text()) != json.loads(verify_seal.read_text()):
        raise ValueError('Refitted rank-four model seal differs from the source fit.')
    scores = ref / 'base_candidate_scores.csv.gz'
    run(fitter / 'export_scores.py', '--train-dir', inputs, '--inputs', inputs,
        '--singles', inputs / 'partner_singles.csv', '--seal', ref, '--out', scores)
    verify(scores.read_bytes(), FROZEN[scores.name], scores)
    for year in YEARS:
        run(RECENT / 'switch/scripts/features.py', '--package', prior, '--source', year,
            '--out', switch / 'inputs')
        for filename in (f'candidates_{year}.csv.gz', f'features_{year}.csv.gz',
                         f'feature_receipt_{year}.json'):
            path = switch / 'inputs' / filename
            verify(path.read_bytes(), FROZEN[filename], filename)


def rescore(prior, switch, out):
    nominations = []
    for method in ('listwise_merged', 'neighbor', 'functional', 'consensus', 'guard'):
        key = f'models/{method}/nominations.csv'
        data = lzma.decompress((RECENT / 'sealed' / method / 'nominations.csv.xz').read_bytes())
        verify(data, EXPECTED['predictions'][key], key)
        path = out / key
        path.parent.mkdir(parents=True)
        path.write_bytes(data)
        nominations.append(path)
    inputs = switch / 'inputs'
    ev = out / 'evaluations'
    run(FULL / 'scoring/evaluate.py', '--panel', inputs / 'nomination_panel.zip',
        '--base-scores', inputs / 'base_candidate_scores.csv.gz',
        '--base-archive', prior / 'expected/scored_nominations.csv.gz',
        '--methods', *nominations, '--out', ev)
    run(FULL / 'scoring/opportunity_split.py', ev)
    run(FULL / 'models/guard/ceiling.py', '--scores', ev / 'shortlist_candidate_evidence.csv.gz', '--out', ev)
    run(FULL / 'scoring/frozen_input_manifest.py', '--methods', *nominations, '--out', ev / 'named_input_hashes.csv')
    for name, digest in EXPECTED['metrics'].items():
        verify((out / name).read_bytes(), digest, name)
    print(f'Rescored five frozen nomination files and verified {len(EXPECTED["metrics"])} derived files.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['summary', 'scores', 'all'])
    parser.add_argument('--work', type=Path, required=True, help='new or empty output directory')
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir(exist_ok=True, parents=True)
    if any(work.iterdir()):
        parser.error('--work must be new or empty')
    if args.mode == 'all' and any(not (FULL / 'inputs' / f'dmso_{y}.xz').exists() for y in YEARS):
        run(ROOT.parents[1] / 'reproduce.py', 'prepare')
    if args.mode == 'summary':
        ledger = work / 'all_scored_slots.csv.gz'
        ledger.write_bytes(frozen_gzip(ledger.name))
    else:
        prior, switch = panel_inputs(work)
        if args.mode == 'scores':
            rescore(prior, switch, work / 'full')
        else:
            refit_reference(prior, switch, work)
            run(FULL / 'reproduce.py', '--prior', prior, '--switch', switch, '--out', work / 'full')
        ledger = work / 'full/evaluations/all_scored_slots.csv.gz'
    run(ROOT / 'summarize.py', '--ledger', ledger, '--reference',
        ROOT / 'results/nomination_summary.csv', '--out', work / 'nomination_summary.csv')


if __name__ == '__main__':
    main()
