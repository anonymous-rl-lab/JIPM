"""Rescore the supplied ATR predictions or refit the predeclared comparison from bundled measurements."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
JOBS = [f"r{r}_f{f}_D{d}_Y{3-d}" for r in range(2) for f in range(5) for d in (1, 2)]
BASE = ROOT.parents[2] / "base"
ENV = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
           PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg")


def run(*args):
    subprocess.run([sys.executable, "-B", *map(str, args)], check=True, env=ENV)


def file_hash(path):
    with path.open("rb") as f:
        return sha256(f.read()).hexdigest()


def assert_reference(fresh):
    import pandas as pd
    from numpy import allclose
    for arm in ("primary", "fair"):
        for file in ("effects.csv", "moderator_contrast.csv", "largest_changes.csv", "fold_effects.csv",
                     "diagnostic_policy.csv"):
            ref = pd.read_csv(ROOT/"analysis"/arm/file)
            new = pd.read_csv(fresh/"analysis"/arm/file)
            if not ref.columns.equals(new.columns) or len(ref) != len(new):
                raise ValueError(f"Table schema changed for {arm}/{file}")
            for field in ref:
                if ref[field].dtype.kind in "fiu":
                    if not allclose(new[field], ref[field], rtol=0, atol=1e-7, equal_nan=True):
                        raise ValueError(f"Numerical mismatch in {arm}/{file}/{field}")
                elif not new[field].equals(ref[field]):
                    raise ValueError(f"Field mismatch in {arm}/{file}/{field}")
    expected=json.loads((ROOT/"analysis/final/gate.json").read_text())
    observed=json.loads((fresh/"analysis/final/gate.json").read_text())
    if expected!=observed:
        raise ValueError("Transfer decision or protocol differs from the deposited adjudication")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("check", "prepare", "score", "refit"))
    ap.add_argument("--work", type=Path, default=Path("replay"))
    ap.add_argument("--base", type=Path, default=BASE, help="Shared experimental inputs and native fitting code")
    ap.add_argument("--workers", type=int, default=1, help="Concurrent outer fits (one BLAS thread per fit)")
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from materialize import restore_atr
    restore_atr()
    for relative,expected in json.loads((ROOT/"manifest.json").read_text())["sha256"].items():
        if file_hash(ROOT/relative)!=expected:
            raise ValueError("Package checksum mismatch: "+relative)
    if a.mode=="check":
        print("All archived member SHA-256 digests match.")
        return
    if a.work.exists() and any(a.work.iterdir()):
        raise ValueError("--work must be new or empty")
    work=a.work.resolve()
    work.mkdir(parents=True,exist_ok=True)
    if a.mode in ("prepare","refit"):
        base = a.base.resolve()
        prepared = work/"prepared"
        run(base/"trio/atr/reproduce.py", "--base", base, "--output", prepared, "--prepare-only")
        if a.mode=="prepare":
            print(prepared)
            return
    if a.mode == "score":
        fits = ROOT/"engine/fits"
        fair = ROOT/"fair/out"
        moderator = ROOT/"probe/results/moderator_oof.csv.gz"
        targets = ROOT/"evidence/all_targets_FOR_SCORING.csv"
    else:
        if not 1<=a.workers<=8:
            ap.error("--workers must be between 1 and 8")
        fits=work/"engine/fits"
        fair=work/"fair/out"
        probes=work/"probe/inputs"
        jobs=[f"r{r}_f{f}:{rep}" for r in (0,1) for f in range(5) for rep in (1,2)]
        def fixed(job):
            run(ROOT/"engine/fit_alignment.py","--source",prepared,"--output",fits,"--probes",probes,job)
        def retuned(job):
            run(ROOT/"fair/fit_sensitivity.py","--prepared",prepared,"--output",fair,"--jobs",job)
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            list(ex.map(fixed,JOBS))
            list(ex.map(retuned,jobs))
        run(ROOT/"engine/verify_archive.py","--published",base/"engine/studies/atr_v3",
            "--fits",fits,"--output",work/"engine/reference_check.json")
        run(ROOT/"fair/seal_sensitivity.py","--prepared",prepared,"--output",fair,"--primary",fits)
        run(ROOT/"probe/moderator.py","--atr",prepared,"--inputs",probes,"--results",work/"probe/results")
        moderator=work/"probe/results/moderator_oof.csv.gz"
        targets=prepared/"data/all_targets_FOR_SCORING.csv"
    lock=ROOT/"protocol/ATR_ALIGNMENT_PROTOCOL.md"
    for kind,folder in (("primary",fits),("fair",fair)):
        run(ROOT/"analysis/score_alignment.py","--fits",folder,"--moderator",moderator,
            "--targets",targets,"--protocol",lock,"--output",work/"analysis"/kind)
    run(ROOT/"analysis/adjudicate.py","--primary",work/"analysis/primary",
        "--fair",work/"analysis/fair","--protocol",lock,"--out",work/"analysis/final")
    run(ROOT/"plot_results.py","--analysis",work/"analysis","--output",work/"figures")
    assert_reference(work)
    print("Paired losses, subgroup contrasts, resampling ranges and decisions match the delivered results.")


if __name__ == "__main__":
    main()
