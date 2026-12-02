"""Run all archived Hsp12 experiment interfaces with their original train, group and validation protocol."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--engine',required=True,type=Path,help='Hydrated v11 engine folder from the original v11 replay')
    p.add_argument('--out',required=True,type=Path,help='Fresh output directory')
    opt=p.parse_args()
    engine=opt.engine.resolve()
    dest=opt.out.resolve()
    dest.mkdir(parents=True,exist_ok=False)
    common=[sys.executable,'-B',str(engine/'studies/gb37/replay.py')]
    runs={task:common+[task,str(dest/task)] for task in ('hsp36','hsp56','hsp144')}
    runs['decoder']=[sys.executable,'-B',str(engine/'studies/v38/refit.py'),'--output',str(dest/'decoder'),'--base-root',str(engine),'--study','decoder']
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    def fit(item):
        tag,cmd=item
        t=time.monotonic()
        with (dest/(tag+'.log')).open('w') as log:
            rs=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
        return tag,dict(exit=rs.returncode,seconds=round(time.monotonic()-t,2))
    with ThreadPoolExecutor(max_workers=2) as pool:
        reports=dict(pool.map(fit,runs.items()))
    (dest/'receipt.json').write_text(json.dumps(reports,indent=2)+'\n')
    if any(v['exit'] for v in reports.values()): raise SystemExit('See task-specific log in '+str(dest))

if __name__=='__main__': main()
