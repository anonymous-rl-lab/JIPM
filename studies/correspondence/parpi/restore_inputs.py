"""Restore original PARPi data files from the lossless column store (stdlib and NumPy)."""
import argparse
import hashlib
import io
import json
import lzma
import os
import tempfile
import zlib
from pathlib import Path

import numpy as np


def digest(b):
    return hashlib.sha256(b).hexdigest()


def unshuffle(raw, width):
    return np.frombuffer(raw, 'u1').reshape(width, -1).T.copy().tobytes()


def restore(store, destination, patterns=None):
    store, destination = Path(store), Path(destination)
    catalog = json.loads((store / 'layout.json').read_text())
    bank = store / 'values.bin'
    if digest(bank.read_bytes()) != catalog['bank_sha256']:
        raise ValueError('Column store checksum mismatch')
    total = 0
    with bank.open('rb') as fp:
        def blob(key):
            offset, size, codec, width = catalog['blobs'][key]
            fp.seek(offset)
            payload = fp.read(size)
            raw = (lzma.decompress(payload) if codec == 'xz' else
                   zlib.decompress(payload) if codec == 'deflate' else payload)
            return unshuffle(raw, width) if width > 1 else raw

        def text_col(item):
            mode, key, *extra = item
            if mode == 'text':
                return blob(key).split(b'\n')
            values = np.frombuffer(blob(key), '<f8')
            tokens = [repr(float(x)).encode() for x in values]
            if extra:
                for index, token in json.loads(blob(extra[0])):
                    tokens[index] = token.encode()
            return tokens

        for name, spec in catalog['files'].items():
            if patterns and not any(Path(name).match(p) for p in patterns):
                continue
            path = destination / name
            if path.exists():
                if digest(path.read_bytes()) != spec['sha256']:
                    raise ValueError(f'Existing file differs: {name}')
                total += 1
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
                tmp = Path(out.name)
                try:
                    if spec['type'] == 'csv':
                        out.write(spec['header'].encode() + b'\n')
                        for row in zip(*(text_col(c) for c in spec['columns']), strict=True):
                            out.write(b','.join(row) + b'\n')
                    else:
                        arrays = {}
                        for key, dtype, shape, axis, keys, fortran in spec['arrays']:
                            dt = np.dtype(dtype)
                            if axis is None:
                                array = np.frombuffer(blob(keys[0]), dt)
                            elif axis == 1:
                                array = np.column_stack([np.frombuffer(blob(k), dt) for k in keys])
                            else:
                                array = np.concatenate([np.frombuffer(blob(k), dt) for k in keys])
                            array = array.reshape(shape)
                            arrays[key] = np.asfortranarray(array) if fortran else array
                        np.savez_compressed(out, **arrays)
                    out.flush()
                    if digest(tmp.read_bytes()) != spec['sha256']:
                        raise ValueError(f'Original bytes were not reproduced: {name}')
                    os.replace(tmp, path)
                finally:
                    tmp.unlink(missing_ok=True)
            total += 1
    return total


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--store', type=Path, default=Path(__file__).resolve().parent / 'input_store')
    cli.add_argument('--output', type=Path, default=Path(__file__).resolve().parent)
    cli.add_argument('--match', action='append')
    args = cli.parse_args()
    print('Verified restored files:', restore(args.store, args.output, args.match))
