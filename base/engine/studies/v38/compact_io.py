"""Lossless local storage helpers; no model, sample or precision changes."""
from pathlib import Path
import hashlib
import io
import json
import lzma
import shutil
import tarfile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ledger(name):
    """Decode every original decision column and row, preserving order and IDs."""
    path = HERE / 'ledgers' / (name + '_decisions.npz.xz')
    with np.load(io.BytesIO(lzma.decompress(path.read_bytes())), allow_pickle=False) as z:
        m = json.loads(z['metadata_json'].tobytes())
        assert m['format'] == 'pad-categorical-ledger-v2'
        result = {}
        for k, column in enumerate(m['columns']):
            a = z[f'c{k}']
            if column['kind'] == 'dictionary':
                values = np.asarray(column['values'], dtype=object)[a]
            elif column['kind'] == 'paired_identifier_template':
                prefixes = np.asarray(column['prefixes'], dtype=object)[a]
                indices = z[f'c{k}_index']
                stems = [p + str(int(i)).zfill(column['width']) for p, i in zip(prefixes, indices)]
                values = [s + '_A|' + s + '_B' for s in stems]
            elif column['kind'] == 'packed_bool':
                values = np.unpackbits(a)[:m['row_count']].astype(bool)
            else:
                values = a
            result[column['name']] = pd.Series(values, dtype=column['dtype'])
    frame = pd.DataFrame(result)
    assert len(frame) == m['row_count']
    assert hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest() == m['decoded_csv_sha256'], name
    return frame


def hydrate_core(destination, base_root=None):
    """Restore immutable original bytes and verify any shared base-package file."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(HERE / 'core.tar.xz', 'r:xz') as archive:
        for member in archive.getmembers():
            if not member.isfile():
                raise ValueError('Only regular files are allowed in the evidence archive')
            path = destination / member.name
            if not path.resolve().is_relative_to(destination.resolve()):
                raise ValueError('Unsafe evidence archive path')
            path.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as source, path.open('wb') as output:
                shutil.copyfileobj(source, output)
    restore_shared(destination, base_root)
    return destination / 'core'


def restore_shared(destination, base_root=None, prefix=''):
    """Restore byte-identical shared source/input files from the hydrated base."""
    destination = Path(destination)
    manifest = json.loads((HERE / 'BASE_FILE_REFERENCES.json').read_text())
    if base_root is None:
        base_root = HERE.parents[1]
    base_root = Path(base_root).resolve()
    for item in manifest['files']:
        if not item['component_path'].startswith(prefix):
            continue
        source = base_root / item['base_path']
        if not source.is_file():
            raise FileNotFoundError(f'{source}: hydrate the v6 base first, or pass --base-root')
        assert sha(source) == item['sha256'], f'Shared base source mismatch: {source}'
        target = destination / item['component_path']
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)


def hydrate_upstream(destination):
    """Expose every archived scientific source byte in a disposable work tree."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(HERE / 'upstream.tar.xz', 'r:xz') as archive:
        for member in archive.getmembers():
            path = destination / member.name
            if not member.isfile() or not path.resolve().is_relative_to(destination.resolve()):
                raise ValueError('Unsafe scientific source archive path')
            path.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as source, path.open('wb') as output:
                shutil.copyfileobj(source, output)
    for item in json.loads((HERE / 'SOURCE_INDEX.json').read_text())['files']:
        if item['storage'] == 'shared_base':
            continue
        assert sha(destination / item['component_path']) == item['sha256'], item['component_path']
    return destination / 'upstream'
