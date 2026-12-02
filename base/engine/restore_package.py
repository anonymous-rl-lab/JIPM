#!/usr/bin/env python3
"""Restore losslessly bundled original code and paper data, preserving edits."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / 'manifest/package_payload.json'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def ensure_payload():
    spec = json.loads(MANIFEST.read_text())
    archive = ROOT / spec['archive']
    if digest(archive) != spec['sha256']:
        raise ValueError('The bundled data archive failed SHA-256 validation.')
    needed = {}
    for entry in spec['files']:
        target = ROOT / entry['path']
        if not target.resolve().is_relative_to(ROOT):
            raise ValueError('Invalid package path: ' + entry['path'])
        if target.exists():
            if not target.is_file() or digest(target) != entry['sha256']:
                raise ValueError('Existing file differs from the release; preserved without overwrite: ' + entry['path'])
        else:
            needed[entry['path']] = entry
    restored = 0
    if needed:
        with tarfile.open(archive, 'r:xz') as packed:
            members = {m.name: m for m in packed.getmembers()}
            for name, entry in needed.items():
                member = members.get(name)
                if member is None or not member.isfile():
                    raise ValueError('Missing regular file in data archive: ' + name)
                data = packed.extractfile(member).read()
                if len(data) != entry['bytes'] or hashlib.sha256(data).hexdigest() != entry['sha256']:
                    raise ValueError('Restored data failed integrity check: ' + name)
                target = ROOT / name
                target.parent.mkdir(parents=True, exist_ok=True)
                fd, temporary = tempfile.mkstemp(prefix='.pad_restore_', dir=target.parent)
                try:
                    with os.fdopen(fd, 'wb') as handle:
                        handle.write(data)
                    try:
                        os.link(temporary, target)
                    except FileExistsError:
                        if not target.is_file() or digest(target) != entry['sha256']:
                            raise ValueError('File created during restoration differs; preserved without overwrite: ' + name)
                finally:
                    if os.path.exists(temporary):
                        os.unlink(temporary)
                restored += 1
    return {'status': 'PASS', 'files_checked': len(spec['files']),
            'files_restored': restored, 'method': 'lossless source-and-data archive restoration'}


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(ensure_payload(), indent=2))
