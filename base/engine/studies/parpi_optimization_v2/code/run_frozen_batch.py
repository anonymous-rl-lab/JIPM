#!/usr/bin/env python3
"""Execute the frozen full/resplit matrix, with at most two numerical jobs."""
from pathlib import Path
import argparse,concurrent.futures,hashlib,json,os,subprocess,sys,time

ROOT=Path(__file__).resolve().parents[1]

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--phase',choices=['full','resplit','all'],default='all')
    ap.add_argument('--workers',type=int,default=2)
    ap.add_argument('--study',type=Path,default=ROOT.parent/'pad_external_v1_work')
    ap.add_argument('--matched-dir',type=Path,default=ROOT/'agents/measurement')
    args=ap.parse_args();freeze=ROOT/'protocol/algorithm_freeze.json'
    locked=json.loads(freeze.read_text());assert locked['status']=='FROZEN_AFTER_TARGET_SMOKE'
    (ROOT/'logs/frozen').mkdir(parents=True,exist_ok=True)
    jobs=[]
    for stage in (['full','resplit'] if args.phase=='all' else [args.phase]):
        for year in [2023,2022]:
            split_seeds=[None] if stage=='full' else locked['repeated_split_seeds']
            for split_seed in split_seeds:
                for rep in [1,2]:
                    name=f'{year}_D{rep}_Y{3-rep}'
                    if split_seed is not None:name+=f'_split_{split_seed}'
                    out=ROOT/'results'/f'frozen_{stage}'/name
                    cmd=[sys.executable,str(ROOT/'code/run_integrated.py'),'--stage',stage,'--year',str(year),'--rep',str(rep),
                         '--study',str(args.study),'--matched-dir',str(args.matched_dir),'--output',str(out),'--freeze',str(freeze),
                         '--seeds',','.join(map(str,locked['landmark_seeds'])),'--threads','2']
                    if stage=='full':cmd+=['--ablations']
                    else:cmd+=['--split-file',str(ROOT/'protocol/repeated_splits'/f'{year}_split_{split_seed}.csv')]
                    jobs.append((stage,name,out,cmd))
    def run(job):
        stage,name,out,cmd=job;log=ROOT/'logs/frozen'/f'{stage}_{name}.log'
        done=out/'completion.json'
        if done.exists():
            manifest=json.loads((out/'input_manifest.json').read_text())
            assert manifest['algorithm_freeze_sha256']==digest(freeze)
            return {'name':name,'stage':stage,'status':'ALREADY_COMPLETE','completion_sha256':digest(done)}
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
        began=time.monotonic()
        print(json.dumps({'event':'start','stage':stage,'job':name}),flush=True)
        with log.open('w') as f:result=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,env=env)
        record={'name':name,'stage':stage,'status':'COMPLETE' if result.returncode==0 else 'FAILED','exit_code':result.returncode,
                'seconds':time.monotonic()-began,'log':str(log)}
        if result.returncode==0:record['completion_sha256']=digest(done)
        print(json.dumps({'event':'finished',**record}),flush=True)
        return record
    records=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        for future in concurrent.futures.as_completed([executor.submit(run,j) for j in jobs]):
            records.append(future.result())
            (ROOT/'reports'/f'frozen_batch_{args.phase}.json').write_text(json.dumps(records,indent=2)+'\n')
    if any(x['status']=='FAILED' for x in records):raise SystemExit('A frozen job failed; inspect its log before resuming.')

if __name__=='__main__':main()
