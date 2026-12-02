"""Byte-exact storage of PARPi DMSO feature tables using shared fit inputs.

Local differences from separately aggregated measures are preserved by reversible
bitwise XOR. Nothing is rounded or estimated during reconstruction.
"""
import argparse
import hashlib
import json
import lzma
import os
import tempfile
from pathlib import Path

import numpy as np


def _transform(stream, matched, year):
    size = int.from_bytes(stream[:8], 'little')
    meta = json.loads(stream[8:8 + size])
    n = len(meta['pairs'])
    prefix = stream[:8 + size]
    raw = np.frombuffer(stream[8 + size:], 'u1')
    data = raw.reshape(-1, 8, n).transpose(0, 2, 1).copy().view('<u8').reshape(-1, n)
    for rep in (1, 2):
        with np.load(matched / f'matched_features_{year}_D{rep}.npz', allow_pickle=False) as z:
            row = {name: i for i, name in enumerate(z['pair_id'])}
            x = z['X'][[row[key] for key in meta['pairs']]]
            columns = z['feature_names'].tolist()
        a = x[:, columns.index('position_ut_a')]
        b = x[:, columns.index('position_ut_b')]
        ab = x[:, columns.index('position_ut_ab')]
        references = {'dmso': x[:, columns.index('balanced_position_baseline_ut_ab')],
                      'epi': (ab-a)-b, 'single_mean': (a+b)/2, 'single_gap': abs(a-b)}
        for field, reference in references.items():
            index = meta['columns'][2:].index(f'{field}{rep}')
            data[index] ^= np.ascontiguousarray(reference, dtype='<f8').view('<u8')
    return prefix + data.view('u1').reshape(-1, n, 8).transpose(0, 2, 1).tobytes()


def convert(year, matched, source, destination, expected):
    source, destination = Path(source), Path(destination)
    if destination.exists():
        if expected and hashlib.sha256(destination.read_bytes()).hexdigest() == expected:
            return
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    data = lzma.compress(_transform(lzma.decompress(source.read_bytes()), Path(matched), year), preset=5)
    if expected and hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f'Original compressed DMSO input {year} checksum differs')
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as fp:
        temp = Path(fp.name)
        try:
            fp.write(data)
            fp.flush()
            os.replace(temp, destination)
        finally:
            temp.unlink(missing_ok=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('year', type=int)
    cli.add_argument('matched', type=Path)
    cli.add_argument('source', type=Path)
    cli.add_argument('destination', type=Path)
    cli.add_argument('--sha256', help='Expected output checksum, required when decoding for reproduction')
    opts = cli.parse_args()
    convert(opts.year, opts.matched, opts.source, opts.destination, opts.sha256)
