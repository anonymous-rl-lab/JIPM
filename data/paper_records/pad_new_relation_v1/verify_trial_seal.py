"""Verify the whole pre-reference trial, including conditions and fixed probes."""
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parent


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def verify(path=None):
    seal_path = Path(path) if path else ROOT/'protocol/prediction_seal.json'
    seal = json.loads(seal_path.read_text())
    for rel, digest in seal['bound_files'].items():
        if sha(ROOT/rel) != digest:
            raise ValueError('Frozen trial file changed: '+rel)
    manifest = json.loads((ROOT/'protocol/pre_reference_inputs_and_predictions_manifest.json').read_text())
    for rel, item in manifest.items():
        if sha(ROOT/rel) != item['sha256']:
            raise ValueError('Frozen input/model/prediction changed: '+rel)
    print(json.dumps(dict(passed=True, prediction_seal_sha256=sha(seal_path),
        bound_files=len(seal['bound_files']), input_model_prediction_files=len(manifest))))
    return seal


if __name__ == '__main__':
    verify(sys.argv[1] if len(sys.argv)>1 else None)
