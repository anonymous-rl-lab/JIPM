"""Restore original gzip bytes for score tables that are shared in lossless XZ form."""
import hashlib
import json
import lzma
from pathlib import Path
import zlib

ROOT = Path(__file__).resolve().parent


def frozen_gzip(name: str) -> bytes:
    """Return the compressed source file with its archived name and SHA-256."""
    record = json.loads((ROOT / 'recent/ledger_signatures.json').read_text())[name]
    text = lzma.decompress((ROOT / record['payload']).read_bytes())
    enc = zlib.compressobj(record['level'], zlib.DEFLATED, -15)
    body = enc.compress(text)
    if record['sync']:
        body += enc.flush(zlib.Z_SYNC_FLUSH)
    data = bytes.fromhex(record['header']) + body + enc.flush() + bytes.fromhex(record['trailer'])
    if hashlib.sha256(data).hexdigest() != record['sha256']:
        raise ValueError(f'Original gzip signature differs for {name}.')
    return data
