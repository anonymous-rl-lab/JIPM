"""Replay static Hsp12 baselines and the matched repeat-trajectory evidence from their original releases."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hsp-audit',required=True,type=Path,help='Extracted PaD_Hsp12_Jonikas_audit.zip')
    parser.add_argument('--proxy-audit',required=True,type=Path,help='Extracted PaD_Hsp12_Switch_Replay_and_Data_Audit.zip')
    parser.add_argument('--out',required=True,type=Path,help='New writable scratch folder')
    args=parser.parse_args()
    src=args.hsp_audit.resolve()/'response_audit'
    dest=args.out.resolve()
    dest.mkdir(parents=True,exist_ok=False)
    static=dest/'static144'
    static.mkdir()
    for mod in ['hsp_blind','hsp_new','hsp_conditional','analysis','evidence']:
        shutil.copytree(src/mod,static/mod)
    calls=[('hsp_blind/archive/scale/run.py','--inputs','hsp_blind/input','--out','hsp_blind/results/rebuilt','--workers','2'),
           ('hsp_blind/archive/scale/paired_objectives.py','--results','hsp_blind/results/rebuilt'),
           ('hsp_blind/verify_isolation.py',),('hsp_new/run.py',),('hsp_new/diagnose.py',),
           ('hsp_conditional/run.py',),('analysis/pair_review.py','--new','hsp_new/results/pair_predictions.csv'),
           ('evidence/audit_hsp.py','--candidate','hsp_new/results/pair_predictions.csv')]
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    for cmd in calls:
        subprocess.run([sys.executable,'-B',*cmd],cwd=static,env=env,check=True)
    proxy=args.proxy_audit.resolve()
    subprocess.run([sys.executable,'-B',str(proxy/'next_pad_pilot/replay.py'),str(proxy),str(dest/'proxy524')],env=env,check=True)

if __name__=='__main__': main()
