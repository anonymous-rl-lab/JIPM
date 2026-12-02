"""Recompute all six projected Jurkat measurements and attach them to the original 49 nominations."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import pandas as pd

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    a=parser.parse_args()
    src,out=a.study.resolve(),a.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    primary,ledger=out/'primary',out/'ledger'
    primary.mkdir()
    ledger.mkdir()
    for f in ('K562_denominator_49.csv','K562_six_directional_effects.csv'):
        shutil.copy2(src/'ledger'/f,ledger/f)
    lock=src/'ledger/Jurkat_eligible_6.csv'
    projection=src/'primary/projection.npz'
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    def run(*args):
        subprocess.run([sys.executable,'-B',*args],env=env,check=True)
    run(src/'primary/analyze.py',projection,lock,primary)
    run(src/'ledger/finish_tracking.py',ledger,primary)
    run(src/'group_sensitivity/leave_gem_out.py',projection,lock,out/'omissions','--primary-pairs',primary/'primary_pairs.csv')
    for where,filename,old in [(primary,'primary_pairs.csv','primary'),(primary,'all_nt_pairs.csv','primary'),
                               (ledger,'FINAL_49_tracking.csv','ledger'),(out/'omissions','by_pair.csv','group_sensitivity')]:
        pd.testing.assert_frame_equal(pd.read_csv(where/filename),pd.read_csv(src/old/filename),check_exact=False,rtol=1e-10,atol=1e-11)
if __name__=='__main__':
    main()
