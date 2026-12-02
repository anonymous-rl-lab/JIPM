"""Replay synchronized ATR ridge regression while flipping only the RNA parent ordering at query time."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for thread_env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[thread_env] = "1"

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist
from threadpoolctl import threadpool_limits

IDS = ["row_id","pair_id","gene_a","gene_b","hgnc_a","hgnc_b"]
SPLIT = ["repeat","fold","input_rep","target_rep"]


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def views(coords, swapped, land, reference, fit, bandwidth):
    median = max(float(np.median(pdist(np.r_[coords[reference],swapped[reference]],"sqeuclidean"))),1e-8)
    diagonal = (np.sum((coords[fit]-swapped[fit])**2,axis=1) / median).astype(np.float32)
    return (coords[land],median,bandwidth), np.exp(-bandwidth*diagonal)


def rbf(coords, view):
    landmark, median, bandwidth = view
    return np.exp(-bandwidth * (cdist(coords,landmark,"sqeuclidean") / median).astype(np.float32))


def run(name,source,sealed,out):
    from atr_core import FeatureBank, nystrom, fit_ridge
    start = time.monotonic()
    split_name, rep_suffix = name.rsplit("_D",1)
    rep = int(rep_suffix[0])
    sp_path=source/"protocol/splits"/(split_name+".json")
    config_path=source/"results"/name/"selected_configs.json"
    label_path=source/"protocol/training_labels"/(split_name+".csv")
    config=json.loads(config_path.read_text())["joint"]
    spec=json.loads(sp_path.read_text())
    fixed={"family":"joint","pca":64,"m":1536,"we":.1,"wd":1.,"alpha":.01}
    if any(config[k]!=v for k,v in fixed.items()):
        raise ValueError("Archived fold parameters differ from locked configuration")
    rows=pd.read_csv(source/"data/eligible_features.csv").set_index("row_id").loc[spec["universe"]].reset_index()
    ix=pd.Index(rows.row_id)
    fit,query=[ix.get_indexer(spec[k]) for k in ("outer_train","outer_test")]
    assert len(rows)==15750 and len(fit)==12600 and len(query)==3150
    assert ix.is_unique and np.array_equal(np.sort(np.r_[fit,query]),np.arange(len(rows)))
    target=f"rep{3-rep}_target"
    known=pd.read_csv(label_path,usecols=["row_id",target]).set_index("row_id")
    assert known.index.is_unique and set(known.index)==set(ix[fit])
    labels=known[target].reindex(ix).to_numpy()
    assert np.isfinite(labels[fit]).all() and np.isnan(labels[query]).all()
    bank=FeatureBank(source/"data",rows,fit,rep,seed=spec["landmark_seed"])
    e,es=bank.E(config["pca"])
    d,ds=bank.d,bank.ds
    land=bank.land[:config["m"]]
    ev,ed=views(e,es,land,bank.ref,fit,config["we"])
    dv,dd=views(d,ds,land,bank.ref,fit,config["wd"])
    norm=float(np.mean(.5*(1+ed*dd)))

    # Only these identifiers determine the source of the expression fingerprints.
    # All genetic-pair outcome/function columns and the canonical training input are identical.
    flipped=rows.copy()
    for first,second in [("gene_a","gene_b"),("hgnc_a","hgnc_b")]:
        flipped.loc[query,first]=rows.loc[query,second].to_numpy()
        flipped.loc[query,second]=rows.loc[query,first].to_numpy()
    scrambled=FeatureBank(source/"data",flipped,fit,rep,seed=spec["landmark_seed"],state=bank.state)
    fe,fes=scrambled.E(config["pca"])
    assert np.array_equal(fe[query],es[query]) and np.array_equal(fes[query],e[query])
    assert np.array_equal(fe[land],e[land]) and np.array_equal(fes[land],es[land])
    assert np.array_equal(scrambled.d,d) and np.array_equal(scrambled.ds,ds)

    full=np.empty((len(rows),len(land)),dtype=np.float32)
    for start_row in range(0,len(rows),256):
        s=slice(start_row,start_row+256)
        ec,et,dc,dt=rbf(e[s],ev),rbf(es[s],ev),rbf(d[s],dv),rbf(ds[s],dv)
        full[s]=.5*(ec*dc+et*dt)/norm
    f,inv,diag=nystrom(full,land)
    _,coef,intercept,residual=fit_ridge(f,labels,fit,config["alpha"])
    slope=inv@coef
    assert residual<1e-7
    pred=full[query].astype(float)@slope+intercept
    del f,inv,full
    cross=np.empty(len(query))
    max_cross_error=0.
    for start_row in range(0,len(query),128):
        block=slice(start_row,start_row+128)
        s=query[block]
        fe_orig,fe_swap=rbf(fe[s],ev),rbf(fes[s],ev)
        dc,dt=rbf(scrambled.d[s],dv),rbf(scrambled.ds[s],dv)
        cross_from_reencoded=.5*(fe_orig*dc+fe_swap*dt)/norm
        from_identity=.5*(rbf(e[s],ev)*dt+rbf(es[s],ev)*dc)/norm
        max_cross_error=max(max_cross_error,float(np.max(np.abs(cross_from_reencoded-from_identity))))
        cross[block]=cross_from_reencoded.astype(float)@slope+intercept
    assert max_cross_error==0.
    table=rows.loc[query,IDS].copy()
    table=table.assign(repeat=spec["repeat"],fold=spec["fold"],input_rep=rep,target_rep=3-rep,pred_sync=pred,pred_cross=cross)
    archived_path=sealed/name/"predictions.csv.gz"
    archive=pd.read_csv(archived_path,usecols=IDS+SPLIT+["pred_sync","pred_independent"],float_precision="round_trip")
    table=table.merge(archive.rename(columns={"pred_sync":"archive_sync"}),on=IDS+SPLIT,how="left",validate="one_to_one")
    assert table[["pred_sync","pred_cross","archive_sync","pred_independent"]].notna().all().all()
    error=np.max(np.abs(table.pred_sync-table.pop("archive_sync")))
    assert np.isfinite(error) and error < 1.e-7
    out.mkdir(exist_ok=True,parents=True)
    pred_path=out/(name+".csv.gz")
    table.to_csv(pred_path,index=False,compression={"method":"gzip","mtime":0})
    receipt=dict(job=name,n_train=len(fit),n=len(query),prediction_sha256=sha(pred_path),
                 archived_prediction_sha256=sha(archived_path),train_target_sha256=sha(label_path),
                 split_sha256=sha(sp_path),selection_sha256=sha(config_path),normal_error=float(error),
                 RNA_swap_kernel_max_absolute=max_cross_error,ridge_residual=float(residual),
                 rank=int(diag["rank"]),test_targets_read=False)
    (out/(name+".receipt.json")).write_text(json.dumps(receipt,indent=2)+"\n")
    print(name,round(time.monotonic()-start,2),flush=True)
    return receipt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for a in ("source","sealed","out"):
        p.add_argument("--"+a,required=True,type=Path)
    p.add_argument("--workers",type=int,default=1)
    args=p.parse_args()
    sys.path.insert(0,str((args.source/"code").resolve()))
    jobs=[f"r{r}_f{f}_D{d}_Y{3-d}" for r in range(2) for f in range(5) for d in (1,2)]
    with threadpool_limits(1), ProcessPoolExecutor(max_workers=args.workers) as pool:
        receipts=list(pool.map(partial(run,source=args.source,sealed=args.sealed,out=args.out),jobs))
    combined=pd.concat([pd.read_csv(args.out/(j+".csv.gz"),float_precision="round_trip") for j in jobs])
    assert len(combined)==63000 and not combined.duplicated(["row_id","input_rep","repeat"]).any()
    output=args.out/"predictions.csv.gz"
    combined.to_csv(output,index=False,compression={"method":"gzip","mtime":0})
    summary=dict(jobs=len(jobs),n=len(combined),pairs=combined.pair_id.nunique(),
                 max_normal_difference=max(r["normal_error"] for r in receipts),
                 max_RNA_swap_kernel_error=max(r["RNA_swap_kernel_max_absolute"] for r in receipts),
                 target_reads=0,prediction_sha256=sha(output),fit_plan_sha256=sha(Path(__file__).with_name("FIT_PLAN.md")))
    (args.out/"SEAL.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(summary,flush=True)


if __name__=="__main__":
    main()
