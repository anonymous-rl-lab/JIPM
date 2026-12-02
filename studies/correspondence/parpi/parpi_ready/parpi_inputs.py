"""Native PARPi primary-pair schema and training-only labels."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["row_id", "pair_id", "hgnc_a", "hgnc_b", "group"]
SEEDS = (20281128, 20281129, 20281130)
BATCHES = (2022, 2023)


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify_gate(path):
    if not json.loads(Path(path).read_text()).get("advance_to_parpi") is True:
        raise ValueError("The ATR gate did not release PARPi")


def partitions(rows):
    train = np.flatnonzero(rows.group.isin(["train", "development"]))
    query = np.flatnonzero(rows.group.eq("primary_pair_test"))
    pooled = rows.iloc[train]
    primary = rows.iloc[query]
    parents = set(pooled.hgnc_a) | set(pooled.hgnc_b)
    if not rows.row_id.is_unique or not rows.pair_id.is_unique:
        raise ValueError("Duplicate PARPi pair or row ID")
    if not (primary.hgnc_a.isin(parents) & primary.hgnc_b.isin(parents)).all():
        raise ValueError("Unknown parent among primary rows")
    if set(primary.pair_id) & set(pooled.pair_id):
        raise ValueError("A held-out pair occurred in training")
    return train, query


def read_training(original, matched, release, year, rep):
    code = Path(release) / "engine/studies/parpi_optimization_v2/code"
    sys.path.insert(0, str(code))
    from pad_shared import apply_matched

    data = Path(original) / str(year) / "data"
    rows = pd.read_csv(data / "eligible_features.csv").sort_values("row_id").reset_index(drop=True)
    train, query = partitions(rows)
    target_column = f"rep{3 - rep}_target"
    dev = pd.read_csv(data / "development_targets.csv", usecols=KEY + [target_column])
    if not dev.row_id.is_unique or set(dev.row_id) != set(rows.iloc[train].row_id):
        raise ValueError("Training target rows do not match the training partition")
    check = rows.set_index("row_id").loc[dev.row_id]
    for field in KEY[1:]:
        if not np.array_equal(check[field], dev[field]):
            raise ValueError(f"Training target identities differ in {field}")
    y = rows.row_id.map(dev.set_index("row_id")[target_column]).to_numpy(float)
    if not np.isfinite(y[train]).all() or not np.isnan(y[~np.isin(np.arange(len(rows)), train)]).all():
        raise ValueError("Unexpected training labels or external target exposure")
    path = Path(matched) / f"matched_features_{year}_D{rep}.npz"
    rows = apply_matched(rows, path, rep, mode="guide")
    return data, rows, train, query, y
