"""Fit and seal both PARPi arms before requesting evaluation outcomes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from parpi_inputs import BATCHES, KEY, SEEDS, digest, partitions, verify_gate


def seed_dir(out, year, rep, seed):
    return out / "seeds" / f"{year}_D{rep}" / str(seed)


def seal(original, out, gate):
    per_query, checks, hashes = [], [], {}
    for year in BATCHES:
        data = original / str(year) / "data" / "eligible_features.csv"
        rows = pd.read_csv(data, usecols=KEY + ["gene_a", "gene_b"]).sort_values("row_id").reset_index(drop=True)
        train, query = partitions(rows)
        expected = rows.iloc[np.r_[train, query]].row_id.to_numpy()
        for rep in (1, 2):
            sums = np.zeros(len(expected))
            counts = np.zeros(len(expected), dtype="int64")
            sync, ind = [], []
            for seed in SEEDS:
                path = seed_dir(out, year, rep, seed) / "seed.npz"
                hashes[str(path.relative_to(out))] = digest(path)
                receipt = json.loads(path.with_name("receipt.json").read_text())
                if receipt["seed_sha256"] != hashes[str(path.relative_to(out))] or (
                    receipt["year"], receipt["rep"], receipt["seed"], receipt["n_fit"], receipt["n_query"]
                ) != (year, rep, seed, len(train), len(query)):
                    raise ValueError(f"Unexpected seed receipt for {path}")
                if receipt["read_query_targets"] or receipt["max_swap"] or receipt["native_normalized_kernel_maxdiff"]:
                    raise ValueError(f"Seed audit did not pass for {path}")
                with np.load(path, allow_pickle=False) as run:
                    if not np.array_equal(run["row_id"], expected):
                        raise ValueError(f"Seed row alignment failed for {path}")
                    ssq = run["probe_ssq"]
                    n = run["probe_n"]
                    if not np.isfinite(ssq).all() or (ssq < 0).any() or not np.isin(n, [1535,1536]).all():
                        raise ValueError(f"Invalid alignment contrast for {path}")
                    if not (n[len(train):] == 1536).all() or (n[:len(train)] == 1535).sum() != 1536:
                        raise ValueError(f"Unexpected own-landmark removal for {path}")
                    sums += ssq
                    counts += n
                    sync.append(run["pred_sync"][len(train):])
                    ind.append(run["pred_ind"][len(train):])
            rms = np.sqrt(sums/counts)
            threshold = float(np.median(rms[:len(train)]))
            pred = rows.iloc[query].copy()
            pred["year"], pred["rep"], pred["target_rep"] = year, rep, 3 - rep
            pred["pred_sync"], pred["pred_ind"] = np.mean(sync, axis=0), np.mean(ind, axis=0)
            pred["rms"], pred["threshold"] = rms[len(train):], threshold
            pred["high"] = pred.rms.gt(threshold)
            if not np.isfinite(pred[["pred_sync", "pred_ind", "rms", "threshold"]]).all().all():
                raise ValueError("Nonfinite PARPi predictions")
            checks.append({"year": year, "rep": rep, "train": len(train), "query": len(query),
                           "threshold": threshold, "high": int(pred.high.sum()), "low": int((~pred.high).sum())})
            per_query.append(pred)
    records = pd.concat(per_query, ignore_index=True)
    pred_dir = out / "seal"
    pred_dir.mkdir(parents=True, exist_ok=True)
    path = pred_dir / "predictions.csv.gz"
    records.to_csv(path, index=False, compression={"method": "gzip", "mtime": 0})
    report = {"rows": len(records), "seeds": list(SEEDS), "memberships": checks, "sha256": digest(path),
              "seed_files_sha256": hashes, "gate_sha256": digest(gate),
              "sealed_utc": datetime.now(timezone.utc).isoformat(), "target_files_read_by_trainer_or_sealer": 0}
    (pred_dir / "prediction_seal.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ["gate", "original", "matched", "release", "out"]:
        parser.add_argument("--"+option, required=True, type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    verify_gate(args.gate)
    if (args.out/"seal/prediction_seal.json").exists():
        raise SystemExit("Existing seal. Score it directly or supply a fresh output.")
    args.out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
        env[var] = "1"
    def run(job):
        year, rep, seed = job
        dest = seed_dir(args.out, year, rep, seed)
        dest.mkdir(parents=True, exist_ok=True)
        with (dest/"run.log").open("a") as log:
            command = [sys.executable, str(Path(__file__).with_name("fit_seed.py")),
                       "--original", str(args.original), "--matched", str(args.matched),
                       "--release", str(args.release), "--year", str(year), "--rep", str(rep),
                       "--seed", str(seed), "--out", str(dest)]
            subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    jobs = [(year, rep, seed) for year in BATCHES for rep in (1,2) for seed in SEEDS]
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        list(executor.map(run, jobs))
    print(json.dumps(seal(args.original, args.out, args.gate), indent=2))


if __name__ == "__main__":
    main()
