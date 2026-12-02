"""Restore byte-checked archived prediction/target tables from the unchanged v42 code package."""
from pathlib import Path
import argparse, hashlib, json, subprocess, sys
ROOT=Path(__file__).resolve().parent
def digest(data):return hashlib.sha256(data).hexdigest()
def prepare(src,dest):
    src=Path(src).resolve(); dest=Path(dest).resolve();dest.mkdir(parents=True,exist_ok=True)
    capsule=src/'evidence/parpi_scores.padc'
    if not (dest/'restoration.json').exists():
        subprocess.run([sys.executable,'-B',str(src/'tools/exact_csv_codec.py'),'decode','--capsule',str(capsule),'--output',str(dest/'engine'),'--report',str(dest/'restoration.json')],check=True)
    oldsrc=src/'engine/studies/parpi_external_v1';old=dest/'engine/studies/parpi_external_v1'
    if not (old/'compact_restoration_audit.json').exists():
        subprocess.run([sys.executable,'-B',str(oldsrc/'code/compact_evidence_v2.py'),'restore','--capsule',str(oldsrc/'data/compact'),'--output',str(old)],check=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.destination)
