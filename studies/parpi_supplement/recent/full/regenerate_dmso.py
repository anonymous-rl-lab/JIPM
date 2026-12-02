"""Re-extract untreated measurements from the original GEO count tables and guide reference."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def verify(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f'{path.name}: source checksum differs')


def run(args):
    src = args.raw.resolve()
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError('Use an empty --out directory')
    out.mkdir(parents=True, exist_ok=True)
    raw = out/'raw'
    raw.mkdir()
    cand = args.switch.resolve()/'inputs'
    prior = args.prior.resolve()
    script = raw/'audit_t0.py'
    raw_tools = ROOT.parent / 'partner' / 'raw_aggregation'
    shutil.copyfile(raw_tools / 'audit_t0.py', script)
    fasta = src/'GSE284018_sgRNA_reference_library.fasta.gz'
    verify(fasta, 'fd121321ab2c2e5642d61e00c893cd9dcee8ccac1d8e4aa189bf30d7dd279f18')
    mapping = raw/'gene_mapping_coverage.csv'
    mapping.write_bytes(gzip.decompress((raw_tools / 'gene_mapping_coverage.csv.gz').read_bytes()))
    for year in (2022, 2023):
        source = prior/'inputs'/f'base_train_{year}.csv.gz'
        shutil.copyfile(source,raw/source.name)
        audit = json.loads((ROOT/'inputs'/f'dmso_receipt_{year}.json').read_text())
        filename = audit['geo_raw_file']
        verify(src/filename, audit['geo_raw_sha256'])
        shutil.copyfile(src/filename, raw/filename)
        subprocess.run([sys.executable, str(script), '--raw', str(raw/filename), '--fasta', str(fasta),
                        '--rna-coverage', str(mapping), '--output', str(raw/f't0_{year}')],check=True)
    subprocess.run([sys.executable, str(ROOT/'models/functional/extract_dmso.py'), '--raw', str(raw),
                    '--candidates', str(cand), '--out', str(out)],check=True)
    for year in (2022, 2023):
        audit = json.loads((ROOT/'inputs'/f'dmso_receipt_{year}.json').read_text())
        verify(out/f'features_{year}.csv.gz', audit['output_sha256'])
    print('Both original measured feature tables reproduced exactly.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prior', type=Path, required=True, help='full replay output sources/partner')
    parser.add_argument('--switch', type=Path, required=True, help='full replay output sources/switch')
    parser.add_argument('--raw', type=Path, required=True, help='local original GEO count tables and guide reference')
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args())
