"""Independent split and prediction audit. Reads no outcome values for fold checks."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def ids(x):
    return list(map(int, x))


def fingerprint(values):
    return hashlib.sha256(("\n".join(map(str, sorted(values))) + "\n").encode()).hexdigest()


def genes(rows, row_ids):
    f = rows.loc[row_ids, ["hgnc_a", "hgnc_b"]]
    return set(f.to_numpy().ravel())


def load_maps(path, eligible_genes):
    df = pd.read_csv(path)
    maps = {}
    for key, x in df.groupby("mapping_id"):
        m = x.set_index("recipient_hgnc").donor_hgnc.to_dict()
        assert len(x) == len(m) == len(eligible_genes)
        assert set(m) == set(m.values()) == eligible_genes
        assert all((g == v) == (key == "real") for g, v in m.items())
        maps[key] = m
    assert len(maps) == 6
    return maps


def inspect(source, prepared, maps_path):
    header = pd.read_csv(source / "data/eligible_features.csv", nrows=0)
    assert not any("target" in c for c in header.columns)
    rows = pd.read_csv(source / "data/eligible_features.csv", usecols=["row_id", "pair_id", "hgnc_a", "hgnc_b"]).set_index("row_id")
    old = json.loads((source / "protocol/splits/r0_f0.json").read_text())
    maps = load_maps(maps_path, genes(rows, old["universe"]))
    folds = {}
    target_index = {}
    unique_blocks = {}
    paths = sorted((prepared / "protocol/splits").glob("*.json"))
    assert paths
    for path in paths:
        spec = json.loads(path.read_text())
        subsets = {k: ids(spec[k]) for k in ("universe","inner_train","inner_dev","outer_train","outer_test")}
        for group in subsets.values():
            assert len(group) == len(set(group))
            assert set(group) <= set(subsets["universe"])
        tr, val, fit, test = [subsets[k] for k in ("inner_train", "inner_dev", "outer_train", "outer_test")]
        assert set(val).isdisjoint(tr) and set(tr + val) <= set(fit) and set(fit).isdisjoint(test)
        training_rows = pd.read_csv(prepared / "protocol/training_labels" / (path.stem + ".csv"), usecols=["row_id"])
        assert len(training_rows) == len(fit) and set(training_rows.row_id) == set(fit)
        assert rows.loc[test].pair_id.is_unique
        gt, gv, gf, gq = [genes(rows, ii) for ii in (tr, val, fit, test)]
        assert len(gt) >= 64 and len(gf) >= 64
        cold = gf.isdisjoint(gq)
        seen = gq <= gf
        assert cold != seen
        assert (gv.isdisjoint(gt) if cold else gv.issubset(gt))
        buf = ids(spec["inner_buffer"])
        assert set(buf).isdisjoint(tr+val) and set(buf+tr+val) == set(fit)
        if cold:
            assert not any(gq & other for other in unique_blocks.values())
            unique_blocks[path.stem]=gq
        for name, m in maps.items():
            donor_fit = set(map(m.__getitem__,gf))
            donor_q = set(map(m.__getitem__,gq))
            assert donor_fit.isdisjoint(donor_q) == cold
            assert (donor_q <= donor_fit) == seen
            assert len(set(map(m.__getitem__,gt))) == len(gt)
            dx,dy=set(map(m.__getitem__,gt)),set(map(m.__getitem__,gv))
            assert (dx.isdisjoint(dy) if cold else dy.issubset(dx))
        rec = dict(coverage="cold" if cold else "warm", n_fit=len(fit), n_test=len(test), n_inner_train=len(tr), n_inner_dev=len(val),
                   genes_fit=len(gf), genes_test=len(gq), genes_inner_train=len(gt), genes_inner_dev=len(gv),
                   overlap_outer_genes=len(gq & gf), overlap_inner_genes=len(gt & gv),
                   unused_inner_bridge_training_rows=len(fit) - len(tr)-len(val),
                   sha_target_row_ids=fingerprint(test), gene_maps_checked=len(maps), no_outer_test_labels_in_training_file=True)
        folds[path.stem] = rec
        h=rec["sha_target_row_ids"]
        target_index.setdefault(h,[]).append(path.stem)
    for h, names in target_index.items():
        assert len(names) == 2
        seen, cold = [next(folds[n] for n in names if folds[n]["coverage"]==key) for key in ("warm","cold")]
        assert seen["n_fit"] == cold["n_fit"]
        assert seen["n_inner_train"] == cold["n_inner_train"]
        assert seen["n_inner_dev"] == cold["n_inner_dev"]
    assert len(unique_blocks)==3 and len(set.union(*unique_blocks.values()))==178
    return folds


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--prepared",type=Path,required=True)
    p.add_argument("--maps",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    checks=inspect(a.source,a.prepared,a.maps)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(checks,indent=2,sort_keys=True)+"\n")
    print(a.output,len(checks),"split files validated")

if __name__=="__main__":
    main()
