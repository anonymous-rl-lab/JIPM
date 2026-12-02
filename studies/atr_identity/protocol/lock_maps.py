"""Generate the five ATR RNA-code permutations from unordered-pair and RNA identities only."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

SEEDS = tuple(range(2026113001, 2026113006))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def create(source, out):
    out.mkdir(parents=True, exist_ok=True)
    identity_file = source / "data/eligible_features.csv"
    rna_file = source / "data/gene_expression.npz"
    quality_file = source / "data/gene_quality.csv"
    rows = pd.read_csv(identity_file, usecols=["row_id", "hgnc_a", "hgnc_b"]).set_index("row_id")
    splits = sorted((source / "protocol/splits").glob("r?_f?.json"))
    assert len(splits) == 10
    genes = None
    for split in splits:
        indices = json.loads(split.read_text())
        subset = rows.loc[indices["universe"]]
        current = sorted(set(subset.hgnc_a) | set(subset.hgnc_b))
        assert len(subset) == 15750 and len(current) == 178
        if genes is None:
            genes = current
        assert genes == current
        for partition in ("inner_train", "outer_train"):
            sample = rows.loc[indices[partition]]
            assert set(sample.hgnc_a) | set(sample.hgnc_b) == set(genes)
    quality = pd.read_csv(quality_file).set_index("hgnc_id").loc[genes]
    symbols = quality.approved_symbol.to_dict()
    quality_keys = ["num_cells_filtered", "response_rms_z_vs_core_control",
                    "source_fold_expr_weighted", "expression_missing_fraction"]
    with np.load(rna_file, allow_pickle=False) as rna:
        loc = pd.Index(rna["gene_ids"]).get_indexer(genes)
        assert all(loc >= 0)
        profiles = rna["X"][loc]
        assert np.isfinite(profiles).any(axis=1).all()
        seen_targets = int((rna["target_transcript_indices"][loc] >= 0).sum())
        meta = {"genes_in_file": len(rna["gene_ids"]), "genes_in_panel": len(genes),
                "transcript_coordinates": profiles.shape[1],
                "profiles_with_any_finite_input": int(np.isfinite(profiles).any(axis=1).sum()),
                "genes_with_self_transcript": seen_targets,
                "nonfinite_expression_entries": int((~np.isfinite(profiles)).sum()),
                "quality_columns_nonfinite": {k:int((~np.isfinite(quality[k])).sum()) for k in quality_keys}}
    ids = np.arange(len(genes))
    records = []
    mapping_meta = {}
    for number, seed in enumerate((None, *SEEDS)):
        key = "real" if seed is None else f"perm{number:02d}"
        tries = 0
        if seed is None:
            donor = ids.copy()
        else:
            rng = np.random.default_rng(seed)
            while True:
                donor = rng.permutation(ids)
                tries += 1
                if (donor != ids).all():
                    break
        assert len(np.unique(donor)) == len(genes)
        mapping_meta[key] = {"seed":seed,"draws":tries,"fixed_points":int(sum(donor == ids)),
                             "n_recipients":len(genes),"n_distinct_donors":len(np.unique(donor))}
        for receiver, di in enumerate(donor):
            a, b = genes[receiver], genes[di]
            records.append((key, "" if seed is None else seed, a, b, symbols[a], symbols[b]))
    mapfile = out / "atr_rna_maps.csv"
    with mapfile.open("w", newline="", encoding="utf8") as fd:
        writer = csv.writer(fd, lineterminator="\n")
        writer.writerow(["mapping_id","seed","recipient_hgnc","donor_hgnc","recipient_symbol","donor_symbol"])
        writer.writerows(records)
    meta["split_count"] = len(splits)
    meta["mappings"] = mapping_meta
    meta["all_train_genes_present_each_inner_and_outer_fit"] = True
    meta["sha256"] = {str(p.relative_to(source)):digest(p) for p in (identity_file, rna_file, quality_file, *splits)}
    meta["map_sha256"] = digest(mapfile)
    (out/"atr_rna_map_audit.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(meta["map_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared_atr",type=Path)
    parser.add_argument("--out",type=Path,default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    create(args.prepared_atr, args.out)
