"""Run the five direction studies and the Fong, ATR and PARPi applications."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
DIRECTION = {"e1":"E1","e2":"E2","e3":"E3_E4","e4":"E3_E4","e5":"E5"}
APPLICATIONS = ("fong","atr","parpi")
GROUPS = {"five":list(DIRECTION),"trio":APPLICATIONS,"all":(*DIRECTION,*APPLICATIONS)}
ENV = {**os.environ, **dict.fromkeys(("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS"),"1"), "MPLBACKEND":"Agg", "PYTHONDONTWRITEBYTECODE":"1"}

def run(script, arguments, log):
    with log.open("wb") as stream:
        proc = subprocess.run([sys.executable,"-B",str(script),*map(str,arguments)],env=ENV,stdout=stream,stderr=subprocess.STDOUT)
    if proc.returncode:
        raise RuntimeError(f"{script.name} failed. See {log}\n{log.read_text(errors='replace')[-2500:]}")

@contextmanager
def legacy_group_receipt(output, study, checks):
    success = {"five": "PASS_FIVE_REPLAY", "all": "PASS_COMPLETE_OFFLINE_REPLAY"}
    if study not in success:
        yield lambda: None
        return
    path = output / "V12_REPLAY_REPORT.json"
    record = {"version": 12, "code_release": 17, "study": study,
              "started_utc": datetime.now(timezone.utc).isoformat(), "status": "RUNNING"}

    def save():
        record["checks"] = {name: {"status": "PASS", "report": relative_path}
                            for name, relative_path in checks.items()}
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        temp.replace(path)

    save()
    try:
        yield save
        record["status"] = success[study]
    except BaseException as error:
        record["status"] = "FAIL"
        record["error"] = str(error) or type(error).__name__
        raise
    finally:
        record["finished_utc"] = datetime.now(timezone.utc).isoformat()
        save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study",choices=(*GROUPS,*DIRECTION,*APPLICATIONS,"partner"),default="all")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--threads",type=int,default=1,help="ATR outer jobs to refit concurrently, 1–8")
    args = parser.parse_args()
    out=args.output.resolve()
    if out.is_relative_to(ROOT) or not 1<=args.threads<=8 or not __debug__ or (out.exists() and any(out.iterdir())):
        parser.error("Use an empty external output directory, 1–8 jobs and Python with assertions enabled.")
    out.mkdir(parents=True,exist_ok=True)
    checks={}
    with (legacy_group_receipt(out, args.study, checks) as update_legacy,
          tempfile.TemporaryDirectory(dir=out, prefix=".engine-") as tmp):
        for name in GROUPS.get(args.study,[args.study]):
            dest=out/name
            if name in DIRECTION:
                program=ROOT/"experiments/frozen_five"/DIRECTION[name]/"replay.py"
                arguments=["--root",ROOT,"--output",dest]
                if name in ("e1","e3","e4"):
                    engine=Path(tmp)/"engine"
                    if not engine.exists():
                        shutil.copytree(ROOT/"engine",engine)
                        run(engine/"restore_package.py",[],out/"restore_engine.log")
                        run(engine/"ensure_compact_assets.py",[] if name in ("e1","e3") else ["--tables-only"],out/"restore_tables.log")
                    arguments += ["--engine",engine]
                if name in ("e3","e4"):
                    arguments+=["--study",name]
            elif name=="partner":
                program=ROOT/"studies/within_gene_rho/run_replay.py"
                arguments=["--output-dir",dest]
            else:
                program=ROOT/"trio"/name/("reproduce.py" if name=="atr" else "run.py")
                arguments=["--output",dest]
                if name!="fong":
                    arguments+=["--base",ROOT]
                if name=="atr":
                    arguments+=["--workers",args.threads]
            print(f"Running {name}",flush=True)
            run(program,arguments,out/(name+".log"))
            receipt=dest/"verification.json"
            if json.loads(receipt.read_text())["status"]!="PASS":
                raise RuntimeError(f"Study verification failed: {receipt}")
            checks[name]=receipt.relative_to(out).as_posix()
            update_legacy()
        report={"status":"PASS","study":args.study,"reports":checks}
        (out/"verification.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report))

if __name__=="__main__":
    main()
