"""Apply sealed RNA parent maps to the original equal-budget ATR trainer.

Only the two HGNC keys presented to the expression feature producer are replaced.
The trainer retains the original phenotype columns, splits, target rows, output
pair identifiers, fold-local preprocessing and inner validation sweep.
"""
import argparse
import concurrent.futures
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

# Set before loading a numerical module in spawned workers.
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
             "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_maps(mapping, source):
    df = pd.read_csv(mapping)
    universe = json.loads((source / "protocol/splits/r0_f0.json").read_text())["universe"]
    feature = pd.read_csv(source / "data/eligible_features.csv", usecols=["row_id", "hgnc_a", "hgnc_b"]).set_index("row_id").loc[universe]
    genes = set(feature.hgnc_a).union(feature.hgnc_b)
    assert len(genes) == 178
    maps = {}
    for name, part in df.groupby("mapping_id"):
        table = dict(zip(part.recipient_hgnc, part.donor_hgnc))
        assert len(part) == len(table) == len(genes) and set(table) == set(table.values()) == genes
        assert (part.recipient_hgnc.eq(part.donor_hgnc) == (name == "real")).all()
        maps[name] = table
    assert len(maps) == 6 and "real" in maps
    return maps


def install_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def run_one(job):
    name, split, rep, source, trainer, mapping, output, threads = job
    tick = time.monotonic()
    folder = output / name / f"{split}_D{rep}_Y{3-rep}"
    if (folder / "map_receipt.json").is_file():
        previous = json.loads((folder / "map_receipt.json").read_text())
        assert previous["mapping_table_sha256"] == file_hash(mapping)
        return name, split, rep, 0
    if (folder / "training_complete.json").exists():
        raise RuntimeError(f"Training present without mapping receipt: {folder}")
    core = install_module("atr_core", source / "code/atr_core.py")
    fair = install_module("fit_sensitivity", trainer)
    table = read_maps(mapping, source)[name]

    def mapped_feature_bank(data, rows, fit_indices, rep, **kwargs):
        # P is evaluated in the donor pair's own RNA coordinate roles.
        # Functional feature columns are passed through byte-for-byte.
        rna_rows = rows.copy(deep=False)
        rna_rows = rna_rows.assign(hgnc_a=rows.hgnc_a.map(table), hgnc_b=rows.hgnc_b.map(table))
        assert rna_rows[["hgnc_a", "hgnc_b"]].notna().all().all()
        assert set(rna_rows.hgnc_a.iloc[fit_indices]).union(rna_rows.hgnc_b.iloc[fit_indices]) == set(table)
        bank = core.FeatureBank(data, rna_rows, fit_indices, rep, **kwargs)
        assert set(bank.gids[bank.training_genes]) == set(table)
        return bank

    adapter = SimpleNamespace(FeatureBank=mapped_feature_bank, **{
        key: getattr(core, key) for key in ("ALPHAS", "sha", "dump", "nystrom", "fit_ridge")
    })
    with threadpool_limits(limits=threads):
        fair.run(source, output / name, split, rep, adapter)
    predictions = pd.read_csv(folder / "predictions.csv.gz")
    grid = pd.read_csv(folder / "inner_grid.csv")
    assert len(predictions) == 3150 and predictions.pair_id.is_unique
    assert grid.groupby("arm").size().to_dict() == {"independent":36, "sync":36}
    done = json.loads((folder / "training_complete.json").read_text())
    assert done["outer_labels_loaded"] is False
    assert np.isfinite(predictions[["pred_sync", "pred_independent"]].to_numpy()).all()
    receipt = dict(mapping_id=name, split=split, input_rep=rep, query_count=len(predictions),
                   mapping_table_sha256=file_hash(mapping), run_source_sha256=file_hash(__file__),
                   native_trainer_sha256=file_hash(trainer), native_core_sha256=file_hash(source/"code/atr_core.py"),
                   validation_budget_per_arm=36, prediction_sha256=file_hash(folder/"predictions.csv.gz"),
                   elapsed_seconds=time.monotonic()-tick)
    atomic = folder / "map_receipt.tmp"
    atomic.write_text(json.dumps(receipt, indent=2) + "\n")
    atomic.replace(folder / "map_receipt.json")
    return name, split, rep, round(time.monotonic()-tick,1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--trainer", type=Path, required=True)
    p.add_argument("--maps", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--mappings", nargs="*", default=["perm01","perm02","perm03","perm04","perm05"])
    args = p.parse_args()
    source, trainer, mapping, output = [x.resolve() for x in (args.source, args.trainer, args.maps, args.out)]
    maps = read_maps(mapping, source)
    assert len(set(args.mappings)) == len(args.mappings) and set(args.mappings).issubset(maps)
    jobs = [(name, f"r{i}_f{j}", rep, source, trainer, mapping, output, args.threads)
            for name in args.mappings for i in range(2) for j in range(5) for rep in (1, 2)]
    output.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = [pool.submit(run_one, job) for job in jobs]
        for n, task in enumerate(concurrent.futures.as_completed(pending),1):
            print("completed",n,"/",len(jobs),*task.result(),flush=True)


if __name__ == "__main__":
    main()
