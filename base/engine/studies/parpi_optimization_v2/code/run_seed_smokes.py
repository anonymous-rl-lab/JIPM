#!/usr/bin/env python3
"""Prespecified seed sensitivity for the successful shared-context candidate."""
from pathlib import Path
import concurrent.futures,json,os,subprocess,sys,time

ROOT=Path(__file__).resolve().parents[1]
PYTHON=ROOT.parent/'pad_external_v1_work/venv/bin/python'
JOBS=[]
for year in [2023,2022]:
    for rep in [1,2]:
        for seed in [20281129,20281130]:
            if (year,rep,seed)==(2023,1,20281129):continue
            JOBS.append((year,rep,seed))

def run(job):
    year,rep,seed=job
    filename=f'fixed_seed_{year}_D{rep}_s{seed}.log'
    goal=ROOT/'results'/f'fixed_seed_check_{year}_D{rep}_s{seed}_m1536_gene_context'/'completion.json'
    if goal.exists():return {'job':job,'status':'existing','completion':str(goal)}
    gene=1 if (year,rep)==(2022,2) else 3
    cmd=[str(PYTHON),'-u',str(ROOT/'code/probe_shared_kernel.py'),'--year',str(year),'--rep',str(rep),
         '--seed',str(seed),'--background','gene_context','--variant','guide','--tag','fixed_seed_check',
         '--gene-grid',str(gene),'--alpha-grid','0.1','--threads','2']
    env=dict(os.environ);env.update(OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
    with (ROOT/'logs'/filename).open('w') as f:p=subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT)
    if p.returncode:raise RuntimeError({'job':job,'returncode':p.returncode,'log':filename})
    d=json.loads(goal.read_text())
    return {'job':job,'status':'complete','mse':d['best']['dev_mse'],'gain_vs_K_pct':d['best']['gain_vs_K_pct']}

if __name__=='__main__':
    start=time.monotonic();results=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for f in concurrent.futures.as_completed([pool.submit(run,x) for x in JOBS]):
            x=f.result();results.append(x);print(json.dumps(x),flush=True)
    (ROOT/'reports/background_seed_smokes.json').write_text(json.dumps({'results':results,'seconds':time.monotonic()-start,'scope':'development stability; algorithm not frozen'},indent=2)+'\n')
