"""Check PARPi input identities and freeze provenance without accessing target data."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inventory(original, matched, release):
    studies = release / "engine/studies"
    source = studies / "parpi_optimization_v2/code"
    files = {
        f"v12/{name}": sha(source / name)
        for name in ("vendor/atr_core.py", "vendor/run_kernel.py", "pad_shared.py", "run_integrated.py")
    }
    report = {"type": "predictor-only preflight", "batch": {}, "sha256": files}
    id_names = ["row_id", "pair_id", "hgnc_a", "hgnc_b", "group"]
    for year in (2022, 2023):
        base = original / str(year) / "data"
        row_path = base / "eligible_features.csv"
        rows = pd.read_csv(row_path, usecols=id_names).sort_values("row_id").reset_index(drop=True)
        if not rows.row_id.is_unique or not rows.pair_id.is_unique:
            raise ValueError(f"Duplicate unordered pair or row ID in {year}")
        rna_path = base / "gene_expression.npz"
        for path in (row_path, rna_path, base / "full_split_with_QC.csv", base / "gene_quality.csv"):
            files[f"{year}/{path.name}"] = sha(path)
        with np.load(rna_path, allow_pickle=False) as expression:
            shape = expression["X"].shape
            transcript_hash = hashlib.sha256(
                "\n".join(expression["transcript_ids"].astype(str)).encode()
            ).hexdigest()
        training = rows.loc[rows.group.isin(["train", "development"])]
        primary = rows.loc[rows.group.eq("primary_pair_test")]
        seen = set(training.hgnc_a) | set(training.hgnc_b)
        overlap = len(set(training.pair_id) & set(primary.pair_id))
        seen_primary = (primary.hgnc_a.isin(seen) & primary.hgnc_b.isin(seen)).sum()
        if overlap or seen_primary != len(primary):
            raise ValueError(f"{year} primary pair and parent coverage checks failed")
        batch = {
            "rows": len(rows), "groups": rows.group.value_counts().to_dict(),
            "n_train_and_development": len(training), "n_primary_with_seen_parents": int(seen_primary),
            "n_primary_pairs_in_training": overlap,
            "rna_dimensions": list(shape), "rna_transcript_order_sha256": transcript_hash,
            "matched_predictors": {},
        }
        for replicate in (1, 2):
            path = matched / f"matched_features_{year}_D{replicate}.npz"
            files[f"{year}/{path.name}"] = sha(path)
            with np.load(path, allow_pickle=False) as predictors:
                for name in id_names:
                    if not np.array_equal(rows[name].to_numpy(), predictors[name]):
                        raise ValueError(f"{year} D{replicate} identity mismatch for {name}")
                x = predictors["X"]
                if x.shape != (len(rows), len(predictors["feature_names"])):
                    raise ValueError(f"{year} D{replicate} predictor shape mismatch")
                batch["matched_predictors"][f"D{replicate}"] = list(x.shape)
        report["batch"][str(year)] = batch
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True, help="Directory containing 2022 and 2023")
    parser.add_argument("--matched", type=Path, required=True)
    parser.add_argument("--release", type=Path, required=True, help="Extracted v12 PaD directory")
    args = parser.parse_args()
    print(json.dumps(inventory(args.original, args.matched, args.release), indent=2, sort_keys=True))
