"""Reproduce frozen ATR RNA inputs from the official Replogle pseudobulk.

This script reads no Herken counts or drug outcomes and fits no representation.
X retains the author's normalized scale and all 8,248 exported expression columns.
Multiple single-gene constructs are averaged using filtered-cell counts.
"""
from pathlib import Path
import hashlib
import json
import sys
import h5py
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
META = WORKSPACE / "data/source_metadata/rna"
PLAN = WORKSPACE / "data/source_metadata/protocol"
SOURCE = HERE / "K562_gwps_normalized_bulk_01.h5ad"
OFFICIAL_MD5 = "a3dfaa94ea8724217f5ecb1e14a5f0c8"


def digest(path, algorithm="sha256"):
    value = hashlib.new(algorithm)
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def strings(values):
    return np.asarray([value.decode() if isinstance(value, bytes) else str(value) for value in values], dtype=str)


def weighted_available(values, weights):
    values = np.asarray(values, dtype=np.float64)
    good = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    return float(np.average(values[good], weights=weights[good])) if good.any() else np.nan


def finite_summary(array):
    finite = np.isfinite(array)
    good = array[finite]
    return {"shape": list(array.shape), "dtype": str(array.dtype), "nonfinite": int((~finite).sum()), "min": float(good.min()), "max": float(good.max()), "mean": float(good.astype(np.float64).mean())}


def main():
    assert SOURCE.stat().st_size == 374587922
    assert digest(SOURCE, "md5") == OFFICIAL_MD5, "Frozen official source MD5 failed"
    protocol = json.loads((PLAN / "protocol_v1.json").read_text())
    assert protocol["sources"]["E"]["file_id"] == 35773217
    split = pd.read_csv(PLAN / "ATR_initial_gene_split.csv")
    assert len(split) == 224 and split["hgnc_id"].is_unique
    split_by_id = split.set_index("hgnc_id")
    mapping = pd.read_csv(META / "Herken_GI1_Replogle_HGNC_mapping.csv").fillna("")
    mapping = mapping[mapping["in_replogle"]].copy()
    mapping["_stable_order"] = mapping["hgnc_id"].str.split(":").str[-1].astype(int)
    mapping = mapping.sort_values("_stable_order").reset_index(drop=True)
    assert len(mapping) == 295 and mapping["hgnc_id"].is_unique
    parsed_obs = pd.read_csv(META / "replogle_K562_gwps_obs_metadata_with_genes.csv").fillna("")
    hgnc = pd.read_csv(META / "hgnc_complete_set.txt", sep="\t", dtype=str).fillna("").set_index("hgnc_id")
    with h5py.File(SOURCE, "r") as source:
        assert source["X"].shape == (11258, 8248)
        obs = {}
        for key, item in source["obs"].items():
            data = item[:]
            obs[key] = strings(data) if data.dtype.kind in {"O", "S", "U"} else data
        obs = pd.DataFrame(obs)
        assert np.array_equal(obs["gene_transcript"].to_numpy(), parsed_obs["gene_transcript"].to_numpy()), "Source order drift"
        obs["parsed_gene_symbol"] = parsed_obs["gene_symbol"].to_numpy()
        transcript_ids = strings(source["var"]["gene_id"][:])
        codes = source["var"]["gene_name"][:]
        categories = strings(source["var"]["__categories"]["gene_name"][:])
        assert codes.min() >= 0 and codes.max() < len(categories)
        transcript_symbols = categories[codes]
        assert len(np.unique(transcript_ids)) == len(transcript_ids) == 8248
        pd.DataFrame({"column_index": np.arange(8248), "transcript_id": transcript_ids, "transcript_symbol": transcript_symbols}).to_csv(HERE / "transcript_metadata.csv", index=False)

        group_indices = []
        for _, row in mapping.iterrows():
            indices = np.flatnonzero(obs["parsed_gene_symbol"].isin(row["replogle_symbols"].split("|")).to_numpy())
            assert len(indices) >= 1
            group_indices.append(indices)
        target_indices = np.sort(np.concatenate(group_indices))
        assert len(target_indices) == len(np.unique(target_indices)) == 311
        cells = obs["num_cells_filtered"].to_numpy(dtype=np.float64)
        assert np.isfinite(cells[target_indices]).all() and (cells[target_indices] > 0).all()
        is_ntc = obs["gene_transcript"].str.contains("_non-targeting_non-targeting_non-targeting", regex=False).to_numpy()
        core = obs["core_control"].to_numpy(dtype=bool)
        assert np.all(is_ntc[core]), "Core controls must be non-targeting"
        control_indices = np.flatnonzero(core & np.isfinite(cells) & (cells > 0))
        assert len(control_indices) == 514
        selected_indices = np.sort(np.r_[target_indices, control_indices])
        selected_X = source["X"][selected_indices, :].astype(np.float32)
        source_nonfinite = ~np.isfinite(selected_X)
        bad_row, bad_col = np.where(source_nonfinite)
        source_nonfinite_counts = {"positive_inf": int(np.isposinf(selected_X).sum()), "negative_inf": int(np.isneginf(selected_X).sum()), "nan": int(np.isnan(selected_X).sum()), "affected_rows": int(source_nonfinite.any(axis=1).sum()), "affected_columns": int(source_nonfinite.any(axis=0).sum())}
        pd.DataFrame({"source_row_index": selected_indices[bad_row], "construct_id": obs.iloc[selected_indices[bad_row]]["gene_transcript"].to_numpy(dtype=str), "column_index": bad_col, "transcript_id": transcript_ids[bad_col], "transcript_symbol": transcript_symbols[bad_col], "source_value": selected_X[bad_row, bad_col]}).to_csv(HERE / "source_nonfinite_entries.csv", index=False)
        # Fixed preprocessing contract: preserve all rows and columns; expose missingness.
        # The model owner will fit a transcript-wise median using training genes only.
        # No cap, global imputation, gene replacement, or outcome-based rule is used here.
        selected_X[source_nonfinite] = np.nan
    index_to_local = {int(source_i): local_i for local_i, source_i in enumerate(selected_indices)}
    control_X = selected_X[[index_to_local[int(i)] for i in control_indices]]
    control_cells = cells[control_indices]
    assert np.isfinite(control_X).all(), "Control RNA requires separate review if nonfinite"
    control_mean = np.average(control_X.astype(np.float64), axis=0, weights=control_cells).astype(np.float32)
    feature_index = {name: i for i, name in enumerate(transcript_ids)}
    X = np.empty((len(mapping), len(transcript_ids)), dtype=np.float32)
    quality_rows = []
    construct_rows = []
    target_feature_indices = []
    metadata_fields = ["UMI_count_unfiltered", "control_expr", "fold_expr", "pct_expr", "mitopercent", "z_gemgroup_UMI", "cnv_score_z", "TE_ratio", "mean_leverage_score", "std_leverage_score", "anderson_darling_counts", "mann_whitney_counts"]
    for i, (_, target) in enumerate(mapping.iterrows()):
        indices = group_indices[i]
        weights = cells[indices]
        block = selected_X[[index_to_local[int(j)] for j in indices]]
        X[i] = np.average(block.astype(np.float64), axis=0, weights=weights).astype(np.float32)
        response = X[i].astype(np.float64) - control_mean.astype(np.float64)
        ensembl = hgnc.loc[target["hgnc_id"], "ensembl_gene_id"]
        target_col = feature_index.get(ensembl, -1)
        target_feature_indices.append(target_col)
        row = {"row_index": i, "hgnc_id": target["hgnc_id"], "approved_symbol": target["approved_symbol"], "original_herken_symbol": target["herken_symbol"], "replogle_symbols": target["replogle_symbols"], "target_ensembl_id": ensembl, "primary_224": target["hgnc_id"] in split_by_id.index, "gene_group": split_by_id.loc[target["hgnc_id"], "gene_group"] if target["hgnc_id"] in split_by_id.index else "outside_primary_224", "construct_count": len(indices), "num_cells_filtered": float(weights.sum()), "num_cells_unfiltered": int(obs.iloc[indices]["num_cells_unfiltered"].sum()), "response_rms_z_vs_core_control": float(np.sqrt(np.nanmean(response ** 2))), "response_mean_abs_z_vs_core_control": float(np.nanmean(np.abs(response))), "response_max_abs_z_vs_core_control": float(np.nanmax(np.abs(response))), "target_expression_column_index": target_col, "target_expression_column_present": target_col >= 0, "target_self_z": float(X[i, target_col]) if target_col >= 0 else np.nan, "target_self_z_vs_control": float(response[target_col]) if target_col >= 0 else np.nan, "finite_expression_fraction": float(np.isfinite(X[i]).mean()), "expression_missing_fraction": float((~np.isfinite(X[i])).mean()), "expression_missing_count": int((~np.isfinite(X[i])).sum()), "target_self_missing": target_col < 0 or not np.isfinite(X[i, target_col]), "source_nonfinite_count": int((~np.isfinite(block)).sum())}
        for field in metadata_fields:
            row["source_" + field + "_weighted"] = weighted_available(obs.iloc[indices][field].to_numpy(), weights)
        fold_values = obs.iloc[indices]["fold_expr"].to_numpy(dtype=np.float64)
        pct_values = obs.iloc[indices]["pct_expr"].to_numpy(dtype=np.float64)
        available = np.isfinite(fold_values) & np.isfinite(pct_values)
        if available.any():
            assert np.allclose(pct_values[available], fold_values[available] - 1, rtol=1e-10, atol=1e-10)
        row["target_knockdown_fraction_estimate"] = 1.0 - row["source_fold_expr_weighted"]
        row["fold_expr_cell_weight_fraction_available"] = float(weights[np.isfinite(fold_values)].sum() / weights.sum())
        row["within_gene_construct_rms_spread"] = float(np.sqrt(np.average(np.nanmean((block.astype(np.float64) - X[i]) ** 2, axis=1), weights=weights))) if len(indices) > 1 else np.nan
        if len(indices) > 1:
            correlations = []
            for first in range(len(indices)):
                for second in range(first + 1, len(indices)):
                    valid = np.isfinite(block[first]) & np.isfinite(block[second])
                    correlations.append(float(np.corrcoef(block[first, valid], block[second, valid])[0, 1]))
            row["within_gene_construct_mean_pearson"] = float(np.mean(correlations))
        else:
            row["within_gene_construct_mean_pearson"] = np.nan
        if row["primary_224"]:
            assert row["num_cells_filtered"] == split_by_id.loc[target["hgnc_id"], "rna_filtered_cells"], "Frozen primary cell-count drift"
        quality_rows.append(row)
        for index in indices:
            construct = obs.iloc[index].to_dict()
            construct.update({"source_row_index": int(index), "hgnc_id": target["hgnc_id"], "approved_symbol": target["approved_symbol"], "aggregate_weight": float(cells[index] / weights.sum())})
            construct_rows.append(construct)
    quality = pd.DataFrame(quality_rows)
    assert not np.isinf(X).any() and np.isfinite(control_mean).all()
    missing_mask = ~np.isfinite(X)
    assert np.all((~missing_mask).any(axis=1)), "A frozen gene has no usable expression; do not replace it"
    assert set(split["hgnc_id"]) <= set(mapping["hgnc_id"])
    id_to_row = {hid: i for i, hid in enumerate(mapping["hgnc_id"])}
    primary_indices = np.array([id_to_row[hid] for hid in split["hgnc_id"]], dtype=np.int64)
    assert not np.isinf(X[primary_indices]).any() and X[primary_indices].shape == (224, 8248)
    common = {"transcript_ids": transcript_ids, "transcript_ensembl_ids": transcript_ids, "transcript_symbols": transcript_symbols, "transcript_names": transcript_symbols, "control_mean": control_mean, "scale": np.asarray("author_UMI_scaled_gemgroup_control_z_pseudobulk"), "control_definition": np.asarray("514 author core_control NTC constructs weighted by filtered-cell count")}
    np.savez_compressed(HERE / "gene_expression.npz", gene_ids=mapping["hgnc_id"].to_numpy(dtype=str), approved_symbols=mapping["approved_symbol"].to_numpy(dtype=str), symbols=mapping["approved_symbol"].to_numpy(dtype=str), X=X, missing_mask=missing_mask, target_transcript_indices=np.asarray(target_feature_indices, dtype=np.int64), num_cells_filtered=quality["num_cells_filtered"].to_numpy(dtype=np.float64), primary_row_indices=primary_indices, primary_gene_ids_in_protocol_order=split["hgnc_id"].to_numpy(dtype=str), **common)
    np.savez_compressed(HERE / "gene_expression_primary.npz", gene_ids=split["hgnc_id"].to_numpy(dtype=str), approved_symbols=mapping.iloc[primary_indices]["approved_symbol"].to_numpy(dtype=str), symbols=mapping.iloc[primary_indices]["approved_symbol"].to_numpy(dtype=str), X=X[primary_indices], missing_mask=missing_mask[primary_indices], target_transcript_indices=np.asarray(target_feature_indices, dtype=np.int64)[primary_indices], num_cells_filtered=quality.iloc[primary_indices]["num_cells_filtered"].to_numpy(dtype=np.float64), gene_groups=split["gene_group"].to_numpy(dtype=str), **common)
    np.savez_compressed(HERE / "control_expression.npz", construct_ids=obs.iloc[control_indices]["gene_transcript"].to_numpy(dtype=str), X=control_X, num_cells_filtered=control_cells, transcript_ids=transcript_ids, transcript_symbols=transcript_symbols, control_mean=control_mean)
    quality.to_csv(HERE / "gene_quality.csv", index=False)
    quality.iloc[primary_indices].to_csv(HERE / "gene_quality_primary.csv", index=False)
    pd.DataFrame(construct_rows).to_csv(HERE / "construct_quality.csv", index=False)
    obs.iloc[control_indices].to_csv(HERE / "control_quality.csv", index=False)
    frozen_primary = quality.iloc[primary_indices]
    report = {"channel": "E: independent direct single-gene RNA, not original PaD P", "source_file": SOURCE.name, "source_size": SOURCE.stat().st_size, "source_md5": digest(SOURCE, "md5"), "source_sha256": digest(SOURCE), "source_X_shape": [11258, 8248], "source_matrix_rows_read": len(selected_indices), "target_constructs": len(target_indices), "control_constructs": len(control_indices), "control_cells_filtered": float(control_cells.sum()), "control_mean_max_abs": float(np.abs(control_mean).max()), "gene_expression": finite_summary(X), "primary_gene_expression": finite_summary(X[primary_indices]), "source_nonfinite_counts": source_nonfinite_counts, "aggregated_missing_entries": int(missing_mask.sum()), "primary_aggregated_missing_entries": int(missing_mask[primary_indices].sum()), "primary_gene_count": len(split), "primary_split_unchanged": True, "primary_gene_group_counts": split["gene_group"].value_counts().to_dict(), "available_target_columns": int((np.asarray(target_feature_indices) >= 0).sum()), "available_primary_target_columns": int((np.asarray(target_feature_indices)[primary_indices] >= 0).sum()), "primary_target_self_z_exact_zero_count": int((frozen_primary["target_self_z"] == 0).sum()), "primary_target_fold_expr_missing": int(frozen_primary["source_fold_expr_weighted"].isna().sum()), "aggregation": "Cell-count-weighted arithmetic mean of source normalized construct profiles, using obs.num_cells_filtered. Any nonfinite contributing construct propagates missingness for that gene/transcript entry. No additional centering applied to X; core-control mean is provided separately.", "row_order": "All295: numeric HGNC ID ascending. Primary224: exact frozen ATR_initial_gene_split.csv row order.", "feature_selection": "All 8248 source expression columns retained in original order. No outcome-guided selection; no target or reciprocal transcript masking.", "missing_data": "Source nonfinite entries converted to NaN with complete source-entry audit and aggregate missing_mask. No extraction-side imputation/capping. The training owner must fit per-transcript median imputation on training genes only and provide identical missingness features to all E models. All frozen genes and columns retained.", "nonfinite_mechanism": "Not established; a zero control SD in individual gemgroups is a possible explanation, not a verified cause.", "normalization_source": "https://pmc.ncbi.nlm.nih.gov/articles/PMC9380471/ STAR Methods, relative z-normalization and UMI normalization", "source_scale": "UMI-scaled within each cell, then z-scored per transcript relative to control cells within each gemgroup, followed by pseudobulk aggregation. Not log1p/TPM/log-fold-change.", "fold_expr_interpretation": "Source target expression ratio; source pct_expr equals fold_expr-1 numerically. The descriptive knockdown estimate is 1-weighted_fold_expr, without clipping. This is not protein knockdown.", "no_model_fit": True, "no_PCA_fit": True, "no_Herken_drug_or_counts_read": True, "dependency_versions": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__, "h5py": h5py.__version__}, "inputs_sha256": {str(path.relative_to(WORKSPACE)): digest(path) for path in [PLAN / "protocol_v1.json", PLAN / "ATR_initial_gene_split.csv", META / "Herken_GI1_Replogle_HGNC_mapping.csv", META / "hgnc_complete_set.txt", META / "replogle_K562_gwps_obs_metadata_with_genes.csv"]}}
    outputs = ["gene_expression.npz", "gene_expression_primary.npz", "control_expression.npz", "gene_quality.csv", "gene_quality_primary.csv", "construct_quality.csv", "control_quality.csv", "transcript_metadata.csv", "source_nonfinite_entries.csv"]
    report["outputs_sha256"] = {name: digest(HERE / name) for name in outputs}
    (HERE / "extraction_manifest.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({key: report[key] for key in ["source_X_shape", "target_constructs", "control_constructs", "control_cells_filtered", "control_mean_max_abs", "gene_expression", "primary_gene_expression", "available_target_columns", "available_primary_target_columns", "primary_target_self_z_exact_zero_count", "primary_target_fold_expr_missing", "primary_split_unchanged"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
