"""Restore original scientific input and prediction files without downloading earlier releases."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import lzma
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
ATR = ROOT / 'atr'
PARPI = ROOT / 'parpi'
INSIGHTS = ROOT.parent / 'insights/jipm_mining'
CHECKS = json.loads((ROOT / 'reconstructed.json').read_text())


def verify_bytes(path, payload):
    if hashlib.sha256(payload).hexdigest() != CHECKS[path.relative_to(REPO).as_posix()]:
        raise ValueError(f'Original file checksum differs: {path}')


def present(path):
    if not path.is_file():
        return False
    verify_bytes(path, path.read_bytes())
    return True


def save(path, payload):
    verify_bytes(path, payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as new:
        tmp = Path(new.name)
        try:
            new.write(payload)
            new.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def csv_gzip(path, lines):
    data = io.BytesIO()
    with gzip.GzipFile(path.stem, 'wb', fileobj=data, mtime=0) as stream:
        for line in lines:
            stream.write(line)
        stream.flush()
    save(path, data.getvalue())


def restore_atr():
    target = ATR / 'evidence/all_targets_FOR_SCORING.csv'
    if not present(target):
        base = REPO / 'base/engine/studies/atr_v3'
        sys.path.insert(0, str(base))
        from codec import Ledger
        save(target, Ledger(base).targets_csv())
    # Independent tuning selected the same configuration in every fold.
    # Each sensitivity export therefore differs only by its fold provenance column.
    for primary in sorted((ATR / 'engine/fits').glob('*/predictions.csv.gz')):
        out = ATR / 'fair/out' / primary.parent.name / primary.name
        if present(out):
            continue
        split = '_'.join(primary.parent.name.split('_')[:2]).encode()
        def records():
            with gzip.open(primary, 'rb') as src:
                for i, line in enumerate(src):
                    fields = line.split(b',')
                    yield b','.join(fields[:6] + [b'split' if i == 0 else split] + fields[6:])
        csv_gzip(out, records())


def restore_parpi():
    sys.path.insert(0, str(PARPI))
    from restore_inputs import restore
    restore(PARPI/'input_store', PARPI)
    sealed = PARPI / 'observed/seal/predictions.csv.gz'
    ledger = PARPI / 'observed/results/pair_ledger.csv.gz'
    if not present(sealed):
        sys.path.insert(0, str(PARPI / 'parpi_ready'))
        from run_transfer import seal
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            shutil.copytree(PARPI/'observed/seeds', work/'seeds')
            seal(PARPI/'data/original', work, PARPI/'evidence/atr_gate/gate.json')
            save(sealed, (work/'seal/predictions.csv.gz').read_bytes())
    if not present(ledger):
        with tempfile.TemporaryDirectory() as temp:
            subprocess.run([sys.executable, '-B', str(PARPI/'parpi_ready/score_transfer.py'),
                            '--gate', str(PARPI/'evidence/atr_gate/gate.json'),
                            '--seal', str(PARPI/'observed/seal'),
                            '--targets', str(PARPI/'data/targets'), '--out', temp],
                           check=True)
            save(ledger, (Path(temp)/'pair_ledger.csv.gz').read_bytes())


def restore_crossed(out, parent_tables, columns, field_mapping, new_fields):
    if present(out):
        return
    payload = lzma.decompress((out.parent/'crossed_columns.f64.xz').read_bytes())
    values = np.frombuffer(payload, dtype='u1').reshape(8, -1).T.copy().view('<f8')
    extras = values.reshape(len(new_fields), -1)
    def lines():
        yield (','.join(columns) + '\n').encode()
        i = 0
        for path in parent_tables:
            with gzip.open(path, 'rt', newline='') as src:
                for row in csv.DictReader(src):
                    for name, value in zip(new_fields, extras[:, i], strict=True):
                        row[name] = repr(float(value))
                    yield (','.join(row[field_mapping.get(col, col)] for col in columns) + '\n').encode()
                    i += 1
        if i != extras.shape[1]:
            raise ValueError('Crossed prediction row counts differ')
    csv_gzip(out, lines())


def restore_insights():
    restore_atr()
    restore_parpi()
    atr_out = INSIGHTS / 'crossed_atr/out/predictions.csv.gz'
    atr_columns = 'row_id pair_id gene_a gene_b hgnc_a hgnc_b repeat fold input_rep target_rep pred_sync pred_cross pred_independent'.split()
    restore_crossed(atr_out, sorted((ATR/'engine/fits').glob('*/predictions.csv.gz')),
                    atr_columns, {}, ['pred_cross'])
    parpi_out = INSIGHTS/'crossed_parpi/predictions.csv.gz'
    parpi_columns = 'row_id pair_id gene_a gene_b hgnc_a hgnc_b year rep target_rep f g b'.split()
    restore_crossed(parpi_out, [PARPI/'observed/seal/predictions.csv.gz'],
                    parpi_columns, {'b':'pred_ind'}, ['f','g'])


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', choices=('atr','parpi','all'), default='all', nargs='?')
    target=parser.parse_args().study
    {'atr':restore_atr, 'parpi':restore_parpi, 'all':restore_insights}[target]()
    print('Verified restored scientific files:', target)
