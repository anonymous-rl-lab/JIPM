#!/usr/bin/env python3
"""Independently compare compact PARPi kernels with the unmodified ATR core.

Uses legal features and already released train/development labels only.  The
fixture deliberately permutes row order, retains PCA64, and uses 64 landmarks.
No held-out target file, raw count file, or experiment-result file is opened.
"""
from pathlib import Path
import hashlib
import json
import pickle
import sys
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import atr_core as core
import run_kernel as compact

ROOT = Path(__file__).resolve().parents[1]
TOL = 1e-7
SEED = 20261129


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def max_difference(first, second):
    a, b = np.asarray(first), np.asarray(second)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise AssertionError(f"Invalid comparison shapes/values: {a.shape}, {b.shape}")
    error = float(np.max(np.abs(a - b))) if a.size else 0.0
    if error > TOL:
        raise AssertionError(f"Numerical equivalence failed: {error} > {TOL}")
    return error


def compact_features(kernels, local_landmarks, config):
    if config["family"] == "additive":
        e, _, _ = core.nystrom(kernels["E"], local_landmarks)
        d, _, _ = core.nystrom(kernels["D"], local_landmarks)
        return np.c_[np.sqrt(config["t"]) * e, np.sqrt(1 - config["t"]) * d]
    matrix = compact.mixed(kernels, config, slice(None))
    return core.nystrom(matrix, local_landmarks)[0]


def main():
    started = time.monotonic()
    source_paths = {
        "atr_core.py": Path(core.__file__),
        "run_kernel.py": Path(compact.__file__),
        "validate_kernel_equivalence.py": Path(__file__),
    }
    sources = {name: digest(path) for name, path in source_paths.items()}
    report = {
        "status": "RUNNING",
        "scope": "Implementation regression only; no model selection or held-out target access",
        "source_sha256": sources,
        "tolerance": TOL,
        "seed": SEED,
        "data_batch": "2023",
        "input_rep": 1,
        "label_rep": 2,
        "heldout_targets_opened": False,
        "raw_count_files_opened": False,
        "experiment_result_files_opened": False,
    }
    destination = ROOT / "audits/kernel_equivalence.json"
    try:
        data = ROOT / "parp_data/2023/data"
        protocol = ROOT / "protocol/experiment_protocol.json"
        access = json.loads((data / "access_audit.json").read_text())
        assert digest(protocol) == (protocol.with_suffix(".sha256")).read_text().split()[0]
        assert access["protocol_sha256"] == digest(protocol)
        assert access["heldout_drug_double_numeric_fields_parsed"] == 0
        assert not access["heldout_target_file_created"]
        input_files = ["eligible_features.csv", "development_targets.csv",
                       "gene_expression.npz", "gene_quality.csv"]
        for name in input_files:
            assert digest(data / name) == access["output_sha256"][name], name
        report["input_sha256"] = {name: digest(data / name) for name in input_files}
        report["protocol_sha256"] = digest(protocol)
        assert sources["atr_core.py"] == "e73a979dc1b976fc63ee1aa6d85ef0ea941b70ecdbae2bd1dc1afbccaea59422"

        legal_features = pd.read_csv(data / "eligible_features.csv")
        permitted_ids = set(legal_features.loc[legal_features.group.isin(["train", "development"]), "row_id"])
        # Inspect identifiers before parsing any released numeric target column.
        label_ids = pd.read_csv(data / "development_targets.csv", usecols=["row_id"])
        assert set(label_ids.row_id) <= permitted_ids
        assert label_ids.row_id.is_unique
        rng = np.random.default_rng(SEED)
        train_sample = rng.choice(legal_features.index[legal_features.group.eq("train")], size=300, replace=False)
        dev_sample = rng.choice(legal_features.index[legal_features.group.eq("development")], size=100, replace=False)
        chosen = rng.permutation(np.r_[train_sample, dev_sample])
        rows = legal_features.loc[chosen].reset_index(drop=True)
        assert set(rows.group) == {"train", "development"}
        fit = rng.permutation(np.flatnonzero(rows.group.eq("train")))
        dev = rng.permutation(np.flatnonzero(rows.group.eq("development")))
        train_genes = np.unique(np.r_[rows.hgnc_a.to_numpy()[fit], rows.hgnc_b.to_numpy()[fit]])
        assert len(train_genes) >= 64
        labels = pd.read_csv(data / "development_targets.csv", usecols=["row_id", "rep2_target"])
        y = rows[["row_id"]].merge(labels, on="row_id", how="left", validate="one_to_one").rep2_target.to_numpy(float)
        assert np.isfinite(y).all()
        report["fixture"] = {
            "n_rows": len(rows), "n_training_rows": len(fit), "n_development_rows": len(dev),
            "n_training_genes": len(train_genes), "pca_components": 64, "landmarks": 64,
            "row_ids_sha256": hashlib.sha256(rows.row_id.to_numpy(dtype="<i8").tobytes()).hexdigest(),
            "row_order_shuffled": True, "fit_order_shuffled": True,
        }
        bank = core.FeatureBank(data, rows, fit, rep=1, seed=20281128, max_landmarks=64)
        original_kernels, original_parameters = bank.components(64, 0.1, 1.0, 64)
        shuffled_subset = rng.permutation(np.r_[fit[:173], dev[:71]])
        report["component_comparisons"] = []
        for name, indices, chunk in [
            ("shuffled_partial_subset", shuffled_subset, 37),
            ("shuffled_all_rows", rng.permutation(len(rows)), 53),
            ("fit_rows_in_noncannonical_order", fit, 64),
        ]:
            kernels, parameters = compact.components_subset(bank, 64, 0.1, 1.0, 64, indices, chunk=chunk)
            errors = {key: max_difference(kernels[key], original_kernels[key][indices]) for key in kernels}
            parameter_errors = {key: max_difference(parameters[key], original_parameters[key]) for key in parameters}
            report["component_comparisons"].append({"case": name, "chunk": chunk, "n_rows": len(indices),
                                                   "kernel_max_abs": errors, "parameter_max_abs": parameter_errors})

        selection_rows = rng.permutation(len(rows))
        selection_lookup = {int(global_index): local for local, global_index in enumerate(selection_rows)}
        inner_train = np.array([selection_lookup[int(v)] for v in fit])
        inner_dev = np.array([selection_lookup[int(v)] for v in dev])
        selection_kernels, _ = compact.components_subset(bank, 64, 0.1, 1.0, 64, selection_rows, chunk=41)
        selection_landmarks = compact.maps_for_rows(selection_kernels, selection_rows, bank.land)
        fit_kernels, fit_parameters = compact.components_subset(bank, 64, 0.1, 1.0, 64, fit, chunk=43)
        query_indices = rng.permutation(len(rows))
        state_bytes = pickle.dumps(bank.state, protocol=5)
        reconstructed_bank = core.FeatureBank(data, rows, fit, rep=1, seed=20281128, max_landmarks=64,
                                              state=pickle.loads(state_bytes))
        report["models"] = []
        common = {"pca": 64, "m": 64, "we": 0.1, "wd": 1.0, "alpha": 1e-4}
        configurations = [
            {**common, "family": "additive", "t": 0.1},
            {**common, "family": "joint"},
            {**common, "family": "PaD", "t": 0.5, "rho": 0.75},
        ]
        for config in configurations:
            full_features, _, _, _ = core.feature_from_cfg(bank, config)
            selection_features = compact_features(selection_kernels, selection_landmarks, config)
            original_vloss, original_tloss, original_rank, _ = core.ridge_path(full_features, y, fit, dev)
            subset_vloss, subset_tloss, subset_rank, _ = core.ridge_path(
                selection_features, y[selection_rows], inner_train, inner_dev)
            assert original_rank == subset_rank
            original_prediction, original_model = core.fit_kernel_model(bank, config, y, fit)
            model = compact.fit_compact(fit_kernels, fit_parameters, bank, config, y, fit)
            chunk_prediction = compact.predict_chunked(bank, model, query_indices, chunk=29)
            different_chunk_prediction = compact.predict_chunked(bank, model, query_indices, chunk=71)
            swapped_prediction = compact.predict_chunked(bank, model, query_indices, swap=True, chunk=31)
            loaded_model = pickle.loads(pickle.dumps(model, protocol=5))
            restored_prediction = compact.predict_chunked(reconstructed_bank, loaded_model, query_indices, chunk=47)
            original_replay = core.replay_kernel_model(bank, original_model)
            errors = {
                "component_feature_projection": max_difference(selection_features, full_features[selection_rows]),
                "selection_development_mse_all_alphas": max_difference(subset_vloss, original_vloss),
                "selection_training_mse_all_alphas": max_difference(subset_tloss, original_tloss),
                "original_vs_compact_predictions": max_difference(chunk_prediction, original_prediction[query_indices]),
                "chunk_size_invariance": max_difference(chunk_prediction, different_chunk_prediction),
                "query_swap_invariance": max_difference(chunk_prediction, swapped_prediction),
                "serialized_model_and_preprocessor_replay": max_difference(chunk_prediction, restored_prediction),
                "original_fit_vs_original_replay": max_difference(original_prediction, original_replay),
                "original_vs_compact_intercept": max_difference(original_model["intercept"], model["intercept"]),
            }
            for key in (["E_beta", "D_beta"] if config["family"] == "additive" else ["beta"]):
                errors[f"original_vs_compact_{key}"] = max_difference(original_model[key], model[key])
            report["models"].append({"configuration": config, "effective_rank": original_rank,
                                     "max_abs_errors": errors, "solver_residual": model["solver_residual"],
                                     "basis_to_landmark_replay_max_abs": model["basis_to_landmark_replay_max_abs"]})
        assert sources == {name: digest(path) for name, path in source_paths.items()}, "Source changed during audit"
        all_errors = [v for model in report["models"] for v in model["max_abs_errors"].values()]
        report["maximum_model_comparison_error"] = max(all_errors)
        report["status"] = "PASS"
    except Exception as exc:
        report["status"] = "FAIL"
        report["error_type"] = type(exc).__name__
        report["error"] = str(exc)
        raise
    finally:
        report["elapsed_seconds"] = time.monotonic() - started
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps({"status": report["status"], "audit": str(destination),
                          "maximum_model_comparison_error": report.get("maximum_model_comparison_error"),
                          "elapsed_seconds": report["elapsed_seconds"]}), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
