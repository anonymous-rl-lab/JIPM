"""Restore the byte-exact ATR RNA input by sharing measured expression rows with PARPi."""
import argparse
import hashlib
import json
import lzma
import os
from pathlib import Path
import tempfile

import numpy as np


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def restore(parpi_file, store, output):
    parpi_file, store, output = map(Path, (parpi_file, store, output))
    info = json.loads((store / 'atr_layout.json').read_text())
    if output.is_file():
        if sha(output) != info['original_sha256']:
            raise ValueError('ATR RNA input already exists with a different checksum')
        return
    if sha(parpi_file) != info['parpi_sha256']:
        raise ValueError('PARPi RNA archive does not match the source used for shared rows')
    blob = lzma.decompress((store / 'atr_values.xz').read_bytes())
    arrays = {}
    for name, offset, size, dtype, shape in info['fields']:
        dt = np.dtype(dtype)
        byte_planes = np.frombuffer(blob[offset:offset+size], 'u1').reshape(dt.itemsize, -1)
        arrays[name] = byte_planes.T.copy().view(dt).reshape(shape)
    partial = arrays.pop('remaining_rows')
    used = np.empty(info['expression_shape'], dtype=partial.dtype)
    used[info['remaining_indices']] = partial
    with np.load(parpi_file, allow_pickle=False) as p:
        used[info['atr_indices']] = p['X'][info['parpi_indices']]
    arrays['used_expression'] = used
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as fp:
        temp = Path(fp.name)
        try:
            np.savez_compressed(fp, **arrays)
            fp.flush()
            if sha(temp) != info['original_sha256']:
                raise ValueError('Reconstructed ATR RNA differs from the original input')
            os.replace(temp, output)
        finally:
            temp.unlink(missing_ok=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parpi_file', type=Path)
    parser.add_argument('store', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    restore(args.parpi_file, args.store, args.output)
