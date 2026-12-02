"""Refit the six exchange scenarios, calibrate the noise, reconstruct D+, and verify every ledger."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def content_hash(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=HERE.parents[2])
    parser.add_argument('--engine', type=Path, help='Optional private, already restored engine outside the bundle')
    parser.add_argument('--output', type=Path, required=True, help='Fresh directory outside the bundle')
    args = parser.parse_args()
    root = args.root.resolve()
    out = args.output.resolve()
    if out.is_relative_to(root) or not __debug__ or os.getenv('PYTHONOPTIMIZE') not in (None, '', '0'):
        parser.error('Choose an output outside the bundle and enable Python assertions.')
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               PYTHONDONTWRITEBYTECODE='1', MPLBACKEND='Agg')

    def run(script, *args):
        subprocess.run([sys.executable, '-B', str(script), *map(str, args)], env=env, check=True)

    if args.engine and args.engine.resolve().is_relative_to(root):
        parser.error('Use a private restored engine outside the released bundle.')

    # The native engine hydrates read-only resources beside its source. Isolate
    # those writes from the immutable release and remove them when finished.
    with tempfile.TemporaryDirectory(dir=out, prefix='.engine-') as private:
        if args.engine:
            engine = args.engine.resolve()
        else:
            engine = Path(private) / 'engine'
            shutil.copytree(root / 'engine', engine)
            run(engine / 'restore_package.py')
            run(engine / 'ensure_compact_assets.py')
        run(engine / 'studies/gb37/paper.py', 'refit', '--experiment', 'simulation', '--output', out / 'sim')
        for scenario in ('B2', 'B3', 'B4', 'B5', 'B6'):
            run(engine / 'reproduce.py', '--output', out / 'extra', 'mechanism', '--scenario', scenario)
        run(engine / 'reproduce.py', '--output', out / 'calibration', 'calibrate')
        run(HERE / 'audit.py', '--engine', engine, '--out', out)
    saved = HERE / 'deliver'
    generated = out / 'deliver'
    expected = sorted(p.name for p in saved.iterdir() if p.is_file())
    if sorted(p.name for p in generated.iterdir()) != expected:
        raise ValueError('The set of E1 outputs has changed.')
    hashes = {}
    for name in expected:
        hashes[name] = content_hash(generated / name)
        if hashes[name] != content_hash(saved / name):
            raise ValueError('E1 reference mismatch: ' + name)
    record = json.loads((generated / 'report.json').read_text())
    record['payload_sha256'] = hashes
    (out / 'verification.json').write_text(json.dumps(record, indent=2) + '\n')


if __name__ == '__main__':
    main()
