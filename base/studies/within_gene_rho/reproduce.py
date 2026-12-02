"""Recompute every primary and supplementary outcome from the archived scored rows."""
import subprocess
import sys
from pathlib import Path

root=Path(__file__).resolve().parent
def run(*args):
    subprocess.run([sys.executable,*args],cwd=root,check=True)

run('evaluate.py')
run('crossbatch.py','pairs.csv.gz','output')
run('confirm_lists.py')
run('secondary.py')
run('robustness.py','pairs.csv.gz','output')
run('anchor_bootstrap.py','output/anchor_ledger.csv','output/anchor_weights_primary.json')
run('anchor_bootstrap.py','output/anchor_ledger.csv','output/anchor_weights_exact_best.json','--sr','sr_best','--kpmf','kpmf_best')
