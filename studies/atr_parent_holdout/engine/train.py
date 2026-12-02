"""Run both ATR correspondence arms on paired parent-coverage splits.

Required prepared/data contents are original v13's gene_expression.npz,
gene_quality.csv and eligible_features.csv. prepared/code/atr_core.py must
contain the included native core. The split-generation step supplies only
outer-training outcomes in prepared/protocol/training_labels/SPLIT.csv.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
from types import SimpleNamespace

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
             "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import atr_core as core
import fit_sensitivity as fair

BASE = Path(__file__).resolve().parent.parent


def string_array_hash(array):
    return hashlib.sha256(json.dumps(array.tolist(), separators=(",", ":")).encode()).hexdigest()


def run_job(job):
    prepared, mapping, output, split, rep, map_name, threads = job
    started = time.monotonic()
    spec_path = prepared / "protocol/splits" / (split + ".json")
    label_path = prepared / "protocol/training_labels" / (split + ".csv")
    table_frame = pd.read_csv(mapping)
    subset = table_frame.loc[table_frame.mapping_id == map_name]
    table = dict(zip(subset.recipient_hgnc, subset.donor_hgnc))
    assert len(table) == 178 and set(table) == set(table.values())
    assert all((a == b) == (map_name == "real") for a,b in table.items())
    spec = json.loads(spec_path.read_text())
    hashes = {name:core.sha(path) for name,path in dict(split=spec_path, mapping=mapping,
                 labels=label_path, core=Path(core.__file__), trainer=Path(fair.__file__),
                 driver=Path(__file__)).items()}
    assert core.sha(prepared/"code/atr_core.py") == hashes["core"]
    output_map = output / map_name
    output_map.mkdir(parents=True, exist_ok=True)
    name = f"{split}_D{rep}_Y{3-rep}"
    dest = output_map / name
    if dest.exists():
        rec = json.loads((dest/"map_receipt.json").read_text())
        assert rec["hashes"] == hashes and rec["mapping"] == map_name
        assert rec["predictions_sha256"] == core.sha(dest/"predictions.csv.gz")
        return (map_name, name, "already sealed")
    feature_audits = []

    def mapped_bank(data, rows, fit_indices, rep, **kwargs):
        genes = set(rows.hgnc_a.iloc[fit_indices]).union(rows.hgnc_b.iloc[fit_indices])
        intended = {table[g] for g in genes}
        mapped = rows.assign(hgnc_a=rows.hgnc_a.map(table), hgnc_b=rows.hgnc_b.map(table))
        assert mapped[["hgnc_a","hgnc_b"]].notna().all().all()
        bank = core.FeatureBank(data, mapped, fit_indices, rep, **kwargs)
        learned = set(bank.gids[bank.training_genes])
        assert learned == intended and np.isin(bank.land,fit_indices).all()
        stage = "inner" if not feature_audits else "outer"
        lookup = dict(zip(rows.row_id, range(len(rows))))
        queries = [lookup[r] for r in spec['outer_test']]
        assert not np.isin(np.asarray(fit_indices), queries).any()
        query_genes = set(rows.hgnc_a.iloc[queries]).union(rows.hgnc_b.iloc[queries])
        if split.endswith("_unseen"):
            assert not (query_genes & genes)
            assert not ({table[g] for g in query_genes} & learned)
        elif split.endswith("_seen"):
            assert query_genes.issubset(genes)
        else:
            raise ValueError("Unrecognized coverage mode: " + split)
        feature_audits.append(dict(stage=stage, real_training_genes=sorted(genes),
              rna_training_donors=sorted(learned), n_fit_rows=len(fit_indices),
              n_query_parents=len(query_genes), n_query_parents_seen=len(query_genes & genes),
              n_landmarks=len(bank.land), landmark_row_ids_sha256=string_array_hash(rows.row_id.iloc[bank.land].to_numpy()),
              fit_row_ids_sha256=string_array_hash(rows.row_id.iloc[fit_indices].to_numpy())))
        return bank

    adapter = SimpleNamespace(FeatureBank=mapped_bank, **{
        key:getattr(core,key) for key in ("ALPHAS","sha","dump","nystrom","fit_ridge")})
    with tempfile.TemporaryDirectory(prefix=name + "_", dir=output_map) as tmp:
        with threadpool_limits(limits=threads):
            fair.run(prepared,Path(tmp),split,rep,adapter)
        fitted = Path(tmp)/name
        pred = pd.read_csv(fitted/"predictions.csv.gz")
        assert pred.row_id.tolist() == spec["outer_test"] and pred.row_id.is_unique
        assert np.isfinite(pred[["pred_sync","pred_independent"]]).all().all()
        grid = pd.read_csv(fitted/"inner_grid.csv")
        assert grid.groupby("arm").size().to_dict() == {"independent":36,"sync":36}
        assert np.isfinite(grid.dev_mse).all()
        assert len(feature_audits) == 2
        receipt = dict(split=split, input_rep=rep, target_rep=3-rep, mapping=map_name,
            hashes=hashes, predictions_sha256=core.sha(fitted/"predictions.csv.gz"),
            feature_fits=feature_audits, budget_per_arm=36,
            n_target=len(pred), elapsed_seconds=time.monotonic()-started)
        (fitted/"map_receipt.json").write_text(json.dumps(receipt, indent=2)+"\n")
        os.rename(fitted, dest)
    return (map_name, name, round(time.monotonic()-started,1))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared",type=Path,default=BASE/"prepared")
    parser.add_argument("--maps",type=Path,default=Path(__file__).with_name("atr_rna_maps.csv"))
    parser.add_argument("--out",type=Path,default=BASE/"fits")
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--threads",type=int,default=2)
    parser.add_argument("--splits",nargs="+",default=[f"b{i}_{c}" for i in range(3) for c in ["seen","unseen"]])
    parser.add_argument("--reps",type=int,nargs="+",default=[1,2])
    parser.add_argument("--mappings",nargs="+",default=["real"]+[f"perm{i:02}" for i in range(1,6)])
    args=parser.parse_args()
    jobs=[(args.prepared.resolve(),args.maps.resolve(),args.out.resolve(),split,r,m,args.threads)
          for m in args.mappings for split in args.splits for r in args.reps]
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending=[pool.submit(run_job,j) for j in jobs]
        for i,f in enumerate(concurrent.futures.as_completed(pending),1):
            print("SEALED", i, "/", len(jobs), *f.result(), flush=True)

if __name__=="__main__":
    main()
