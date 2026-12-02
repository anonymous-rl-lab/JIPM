"""Execute the fixed split/direction queue. Does not score outer outcomes."""
from pathlib import Path
import argparse,concurrent.futures,json,os,subprocess,sys,time
from atr_core import dump,sha
ROOT=Path(__file__).resolve().parents[1]

def run_one(name,rep,threads):
    target=3-rep;log=ROOT/"logs"/f"{name}_D{rep}_Y{target}.log"
    cmd=[sys.executable,str(ROOT/"code/run_job.py"),"--split",name,"--rep",str(rep),
         "--threads",str(threads)]
    env=os.environ.copy()
    for key in ["OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"]:
        env[key]=str(threads)
    t=time.time()
    with log.open("w") as f:
        p=subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT)
    return {"split":name,"input_rep":rep,"exit_code":p.returncode,
            "seconds":time.time()-t,"log":str(log.relative_to(ROOT))}

def main():
    p=argparse.ArgumentParser();p.add_argument("--workers",type=int,default=3)
    p.add_argument("--threads",type=int,default=2);p.add_argument("--cv-only",action="store_true")
    a=p.parse_args()
    names=[f"r{r}_f{f}" for r in range(2) for f in range(5)]
    if not a.cv_only:names+=["historical_split"]
    jobs=[(s,r) for s in names for r in [1,2]]
    manifest={"protocol_sha256":sha(ROOT/"protocol/experiment_protocol_v3.json"),
              "code_sha256":{p.name:sha(p) for p in (ROOT/"code").glob("*.py")},
              "jobs":[{"split":s,"input_rep":r} for s,r in jobs],
              "workers":a.workers,"threads_per_worker":a.threads,
              "start_unix":time.time(),"outer_answers_scored":False}
    dump(ROOT/"protocol/execution_manifest.json",manifest)
    done=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as ex:
        futures={ex.submit(run_one,s,r,a.threads):(s,r) for s,r in jobs}
        for future in concurrent.futures.as_completed(futures):
            result=future.result();done.append(result)
            dump(ROOT/"results/job_status.json",done)
            print(json.dumps(result),flush=True)
    failures=[x for x in done if x["exit_code"]]
    dump(ROOT/"results/queue_completion.json",
         {"jobs":len(done),"failures":failures,"seconds":time.time()-manifest["start_unix"]})
    if failures:raise SystemExit(1)

if __name__=="__main__":main()
