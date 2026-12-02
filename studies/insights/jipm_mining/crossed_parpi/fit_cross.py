"""Sealed test-only RNA parent exchange in the original PARPi native pure aligned fit."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

SEEDS = (20281128, 20281129, 20281130)

def kernel(ec, es, dc, ds, norm):
    return .5 * (ec * dc + es * ds) / norm

def load_fitter(bundle):
    src = bundle.parents[2]/"base/engine/studies/parpi_optimization_v2/code"
    for folder in [bundle/"parpi_ready", bundle.parent/"atr/engine", src, src/"vendor"]:
        sys.path.insert(0, str(folder))

def numeric_check(model, reference, tolerance=1e-7):
    difference = float(np.abs(model-reference).max())
    if not np.isfinite(difference) or difference >= tolerance:
        raise ValueError(f"Reference mismatch: {difference}")
    return difference

def seed_worker(bundle, original, dest, year, rep, seed):
    load_fitter(bundle)
    from atr_core import FeatureBank, nystrom
    from fit_alignment import view, exp_distances
    from fit_seed import block, RidgeStats
    from parpi_inputs import read_training
    data, rows, train, test, y = read_training(original, bundle/"data/matched", bundle.parents[2]/"base", year, rep)
    if np.isfinite(y[test]).any():
        raise ValueError("Unexpected held-out outcome exposure")
    bank = FeatureBank(data, rows, train, rep, seed=seed, max_landmarks=1536)
    ref = bank.land
    ev = view(*bank.E(64), ref, bank.ref, train, .1)
    dv = view(bank.d, bank.ds, ref, bank.ref, train, 1.)
    norm = float(np.mean(.5*(1 + ev[-1]*dv[-1])))
    gram = kernel(*block(ref, ev, dv), norm)
    features, whitening, _ = nystrom(gram, np.arange(len(ref)))
    stats = RidgeStats(whitening)
    del features, gram, whitening
    for start in range(0,len(train),256):
        group = train[start:start+256]
        stats.add(kernel(*block(group,ev,dv), norm), y[group])
    slope, intercept, residual = stats.collapse(.01)
    del stats
    # Change only the identities used to retrieve RNA features for these test rows.
    # Both phenotype parent fields, reference rows, training rows and frozen state remain unchanged.
    switched = rows.copy()
    for ca, cb in [('gene_a','gene_b'),('hgnc_a','hgnc_b')]:
        switched.loc[test, [ca,cb]] = rows.loc[test,[cb,ca]].to_numpy()
    alt = FeatureBank(data, switched, train, rep, seed=seed, max_landmarks=1536, state=bank.state)
    xa, xb = alt.E(64)
    assert np.array_equal(alt.d, bank.d) and np.array_equal(alt.ds, bank.ds)
    assert np.array_equal(xa[test], ev[1][test]) and np.array_equal(xb[test], ev[0][test])
    assert np.array_equal(xa[train], ev[0][train]) and np.array_equal(xb[train], ev[1][train])
    f, g = np.empty(len(test)), np.empty(len(test))
    max_reencode = 0.
    for start in range(0,len(test),256):
        group = test[start:start+256]
        sl = slice(start, start+len(group))
        ec,es,dc,ds = block(group,ev,dv)
        encoded_c, encoded_s = exp_distances(xa[group], xb[group], ev)
        true = kernel(ec,es,dc,ds,norm)
        crossed = kernel(es,ec,dc,ds,norm)
        encoded_crossed = kernel(encoded_c,encoded_s,dc,ds,norm)
        max_reencode = max(max_reencode,float(np.abs(crossed-encoded_crossed).max()))
        f[sl] = true.astype(float) @ slope + intercept
        g[sl] = encoded_crossed.astype(float) @ slope + intercept
    if max_reencode != 0 or not np.isfinite(g).all(): raise ValueError("Counterfactual re-encoding failed")
    archive = bundle/"observed/seeds"/f"{year}_D{rep}"/str(seed)/"seed.npz"
    with np.load(archive,allow_pickle=False) as old:
        assert np.array_equal(old["row_id"][old['is_query']],rows.row_id.iloc[test].to_numpy())
        original_error = numeric_check(f,old["pred_sync"][old["is_query"]])
    out = dest / f"{year}_D{rep}_{seed}.npz"
    np.savez_compressed(out,row_id=rows.row_id.iloc[test].to_numpy(),f=f,g=g)
    receipt = dict(year=year,rep=rep,seed=seed,train=len(train),test=len(test),f_error=original_error,
                   crossed_reencoded_kernel_error=max_reencode,representation_swapped_test_rows=len(test),
                   untouched_phenotype_rows=len(rows),ridge_residual=float(residual),target_read=False,
                   sha256=sha256(out.read_bytes()).hexdigest())
    out.with_suffix(".json").write_text(json.dumps(receipt,indent=2))
    print(f"{year} D{rep} {seed} {len(test)} rows f_error {original_error:.3g}",flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--native",type=Path)
    parser.add_argument("--job",nargs=3,type=int)
    args=parser.parse_args()
    bundle, out=args.bundle.resolve(), args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    if args.job:
        with threadpool_limits(limits=1): seed_worker(bundle,args.native,out,*args.job)
        return
    out_seeds=out/"seeds"
    out_seeds.mkdir(exist_ok=True)
    modspec=importlib.util.spec_from_file_location("original_parpi_reproduce",bundle/"reproduce.py")
    mod=importlib.util.module_from_spec(modspec)
    modspec.loader.exec_module(mod)
    keys=["row_id","pair_id","gene_a","gene_b","hgnc_a","hgnc_b","year","rep","target_rep"]
    archive=pd.read_csv(bundle/"observed/seal/predictions.csv.gz",usecols=keys+["pred_sync","pred_ind"],float_precision="round_trip")
    if archive.duplicated(["year","rep","row_id"]).any(): raise ValueError("Duplicate original prediction")
    jobs=[(year,rep,seed) for year in (2022,2023) for rep in (1,2) for seed in SEEDS]
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        original=mod.native(Path(tmp))
        def fit(job):
            env=dict(os.environ)
            for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","BLIS_NUM_THREADS"):
                env[k]="1"
            subprocess.run([sys.executable,__file__,"--native",str(original),"--bundle",str(bundle),
                            "--out",str(out_seeds),"--job",*map(str,job)],env=env,check=True)
        with ThreadPoolExecutor(max_workers=args.workers) as ex: list(ex.map(fit,jobs))
    holds=[]
    for (year,rep),cell in archive.groupby(["year","rep"],sort=True):
        cell=cell.copy()
        fp,gp=[],[]
        for seed in SEEDS:
            with np.load(out_seeds/f"{year}_D{rep}_{seed}.npz") as z:
                assert np.array_equal(z["row_id"],cell.row_id.to_numpy())
                fp.append(z["f"]); gp.append(z["g"])
        cell['f'],cell['g'],cell['b']=np.mean(fp,axis=0),np.mean(gp,axis=0),cell['pred_ind']
        error=numeric_check(cell.f,cell.pred_sync)
        if len(cell)!=(6486 if year==2022 else 6258): raise ValueError("Population discrepancy")
        holds.append(cell[keys+['f','g','b']])
    final=pd.concat(holds,ignore_index=True)
    path=out/"predictions.csv.gz"
    final.to_csv(path,index=False,compression={'method':'gzip','mtime':0})
    receipts=[json.loads(p.read_text()) for p in sorted(out_seeds.glob('*.json'))]
    report=dict(n=len(final),n_seeds=len(receipts),max_reference_error=max(r['f_error'] for r in receipts),
                max_crossed_reencode_kernel_error=max(r['crossed_reencoded_kernel_error'] for r in receipts),
                sha256=sha256(path.read_bytes()).hexdigest(),eval_outcomes_read=False)
    (out/"receipt.json").write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)

if __name__=="__main__":
    main()
