#!/usr/bin/env python3
"""Validate completed PARPi runs and atomically seal their final predictions.

    python code/seal_predictions.py --root /absolute/experiment/root
    python code/seal_predictions.py --root /absolute/experiment/root --check-only

Four kernel and four external_converged jobs must be complete. Original
external jobs are retained only as numerical history; their predictions and
all development_predictions.csv files are excluded from the prediction seal.
Every completion-recorded output is nevertheless rehashed before sealing.

This program never opens held-out targets or raw count files. It refuses an
existing seal or scoring_targets directory. A candidate predictions_frozen.json
is checked by the original target gate in a temporary directory; only a PASS
is installed, with an atomic no-overwrite filesystem operation. --check-only
also runs that gate against the temporary candidate, then removes it.

The amended EMF/KEMF numerical criteria are enforced from the frozen amendment.
NGMC retains its published fixed-budget/stopping-rule usability check; it is
explicitly NOT declared to have a stationary-gradient convergence certificate.
Local timestamps are provenance records, not external preregistration evidence.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
BATCHES = ["2023", "2022"]
DIRECTIONS = [(1, 2), (2, 1)]
KERNEL_MODELS = ["PaD", "strong_additive", "ordinary_joint", "PaD_ATR_locked",
                 "D_HGB", "natural", "calibrated_natural"]
KERNEL_NUMERICAL = {"PaD", "strong_additive", "ordinary_joint", "PaD_ATR_locked"}
EXTERNAL_FORMS = [f"{family}_{form}" for family in ["EMF_b", "KEMF_b", "NGMC"]
                  for form in ["raw_endpoint", "natural_transport_residual"]]
EXTERNAL_MODELS = EXTERNAL_FORMS + ["best_external"]
MODELS = KERNEL_MODELS + EXTERNAL_MODELS
TEST_GROUPS = {"primary_pair_test", "strict_gene_test", "bridge_secondary_only"}
KERNEL_REQUIRED = {
    "predictions.csv", "selected.json", "input_manifest.json", "kernel_trials.csv",
    "HGB_trials.csv", "numerical_audit.json", "inner_preprocessing_audit.json",
    "final_preprocessing_audit.json", "preprocessing.pkl", "calibration.json",
    "PaD.pkl", "strong_additive.pkl", "ordinary_joint.pkl", "PaD_ATR_locked.pkl", "D_HGB.pkl",
}
EXTERNAL_REQUIRED = {
    "predictions.csv", "selected.json", "run_manifest.json", "trials.csv",
    "development_predictions.csv", "preprocessing/inner_train.json",
    "preprocessing/inner_train.npz", "preprocessing/train_plus_development.json",
    "preprocessing/train_plus_development.npz",
    *(f"models/{name}{suffix}" for name in EXTERNAL_FORMS for suffix in [".json", ".npz"]),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def parse_time(value):
    result = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    require(result.tzinfo is not None, "Recorded timestamps must include their timezone")
    return result.astimezone(timezone.utc)


def file_time(path):
    return datetime.fromtimestamp(Path(path).stat().st_mtime, timezone.utc).isoformat()


def safe_path(base, relative):
    path = (base / relative).resolve()
    require(not Path(relative).is_absolute() and path.is_relative_to(base.resolve()),
            "Manifest path escapes its declared directory: " + str(relative))
    return path


def finite(value, name, nonnegative=False):
    require(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value),
            "Missing/nonfinite numeric diagnostic: " + name)
    result = float(value)
    require(not nonnegative or result >= 0, "Negative numeric diagnostic: " + name)
    return result


def close(left, right, name, rtol=1e-8, atol=1e-12):
    require(math.isclose(finite(left, name), finite(right, name), rel_tol=rtol, abs_tol=atol),
            "Inconsistent numeric diagnostic: " + name)


def require_unblinded_outputs_absent(root):
    require(not (root / "predictions_frozen.json").exists(),
            "An existing predictions_frozen.json must never be overwritten")
    for batch in BATCHES:
        require(not (root / "parp_data" / batch / "scoring_targets").exists(),
                "Refuse to seal after a scoring_targets directory exists: " + batch)


class Ledger:
    """Track both direct seal files and indirectly completion-bound verified bytes."""

    def __init__(self, root):
        self.root = root
        self.verified = {}
        self.files = {}
        self.roles = {}

    def verify(self, relative, expected=None):
        path = safe_path(self.root, relative)
        require(path.is_file(), "Required file is missing: " + relative)
        actual = sha(path)
        require(expected is None or actual == expected, "File hash mismatch: " + relative)
        previous = self.verified.get(relative)
        require(previous is None or previous == actual, "File changed during validation: " + relative)
        self.verified[relative] = actual
        return actual

    def bind(self, relative, role, expected=None):
        require(Path(relative).name != "development_predictions.csv",
                "Development predictions must not enter the prediction seal")
        digest = self.verify(relative, expected)
        self.files[relative] = digest
        self.roles.setdefault(relative, [])
        if role not in self.roles[relative]:
            self.roles[relative].append(role)
        return digest

    def recheck_all(self):
        for name, expected in self.verified.items():
            require(sha(safe_path(self.root, name)) == expected, "File changed before sealing: " + name)


def verify_outputs(root, directory, completion, field, required, ledger):
    outputs = completion.get(field)
    require(isinstance(outputs, dict) and required <= set(outputs),
            "Completion does not bind every required output: " + str(directory))
    total = 0
    for name, expected in outputs.items():
        path = safe_path(directory, name)
        require(path.is_relative_to(root), "Run output escapes experiment root")
        ledger.verify(path.relative_to(root).as_posix(), expected)
        total += path.stat().st_size
    actual_outputs = {path.relative_to(directory).as_posix() for path in directory.rglob("*")
                      if path.is_file() and path.name != "completion.json" and not path.name.endswith(".tmp")}
    require(actual_outputs == set(outputs), "Run contains output files absent from its completion manifest: " + str(directory))
    return {"all_recorded_output_hashes_verified": True, "output_file_count": len(outputs),
            "verified_output_bytes": total}


def verify_source_hashes(record, ledger, prefix=""):
    require(isinstance(record, dict) and record, "Empty recorded source-code manifest")
    result = {}
    for name, expected in record.items():
        relative = prefix + name
        ledger.bind(relative, "scientific_source", expected)
        result[relative] = expected
    return result


def verify_input_hashes(record, batch, ledger):
    require(isinstance(record, dict) and record, "Empty run input manifest")
    for name, expected in record.items():
        ledger.verify(f"parp_data/{batch}/data/{name}", expected)


def kernel_numerical_audit(items):
    require(isinstance(items, list) and len(items) == len(KERNEL_NUMERICAL), "Incomplete kernel numerical audit")
    require({row.get("model") for row in items} == KERNEL_NUMERICAL, "Wrong kernel numerical model set")
    maxima = {"query_swap_max_abs": 0.0, "solver_residual": 0.0, "basis_to_landmark_replay_max_abs": 0.0}
    limits = {"query_swap_max_abs": 2e-7, "solver_residual": 1e-7, "basis_to_landmark_replay_max_abs": 1e-7}
    for row in items:
        for key, limit in limits.items():
            value = finite(row.get(key), row["model"] + "/" + key, True)
            require(value <= limit, "Kernel numerical tolerance exceeded: " + row["model"] + "/" + key)
            maxima[key] = max(maxima[key], value)
    return {"status": "PASS", "maxima": maxima, "limits": limits}


def external_quality(name, record, amendment, protocol, fitting_pairs):
    require(record.get("error") is None, "Final external fit has an error: " + name)
    quality, diagnostics = record.get("quality", {}), record.get("diagnostics", {})
    for key in ["usable", "finite", "improved_training_objective"]:
        require(quality.get(key) is True, "External quality gate failed: " + name + "/" + key)
    require(finite(record.get("coefficient_replay_max_abs"), name + "/coefficient_replay", True) == 0,
            "External saved coefficients did not replay exactly: " + name)
    require(diagnostics.get("observed_unordered_pairs") == fitting_pairs and
            diagnostics.get("observed_directed_entries") == 2 * fitting_pairs,
            "External final fitting-mask size differs from train+development: " + name)
    require(diagnostics.get("seed") == protocol["selection"]["seeds"]["main"], "External final seed changed: " + name)
    if name.startswith("NGMC_"):
        initial = finite(diagnostics.get("initial_training_frobenius"), name + "/initial_training_frobenius", True)
        final = finite(diagnostics.get("final_training_frobenius"), name + "/final_training_frobenius", True)
        count = diagnostics.get("iterations")
        require(isinstance(count, int) and 25 <= count <= protocol["published_external_models"]["NGMC"]["max_iter"],
                "NGMC iteration usability criterion failed: " + name)
        require(final <= initial * (1 + 1e-10), "NGMC training objective did not improve: " + name)
        require(quality.get("at_least_25_iterations") is True and quality.get("converged") is False,
                "NGMC must retain its declared fixed-budget, non-stationary-convergence status")
        require(diagnostics.get("finite_parameters") is True and diagnostics.get("converged") is False,
                "NGMC parameter/convergence diagnostic mismatch")
        expected_status = ("upstream_training_error_increase" if diagnostics["stopped_on_training_increase"]
                           else "fixed_iteration_budget")
        require(quality.get("status") == expected_status, "NGMC stopping status mismatch")
        return {"status": "PASS_USABILITY_NOT_STATIONARY_CONVERGENCE", "usable": True,
                "converged": False, "iterations": count, "stopping_status": expected_status,
                "initial_training_frobenius": initial, "final_training_frobenius": final}

    eligibility = amendment["numerical_eligibility"]
    continuation = amendment["continuation"]
    initial = finite(diagnostics.get("initial_objective"), name + "/initial_objective")
    final = finite(diagnostics.get("final_objective"), name + "/final_objective")
    gradient = finite(diagnostics.get("whitened_gradient_inf_norm"), name + "/whitened_gradient", True)
    canonical_gradient = finite(diagnostics.get("canonical_gradient_inf_norm"), name + "/canonical_gradient", True)
    delta = finite(diagnostics.get("last_objective_relative_delta"), name + "/last_relative_delta", True)
    gradient_met = gradient <= eligibility["either_whitened_gradient_inf_le"]
    objective_met = delta <= eligibility["or_last_relative_objective_delta_le"]
    require(diagnostics.get("success") is True and quality.get("converged") is True and
            quality.get("stricter_numerical_criterion_satisfied") is True and (gradient_met or objective_met),
            "Amended external convergence criterion failed: " + name)
    require(final <= initial + 1e-10 * max(1.0, abs(initial)), "External objective worsened from warm start: " + name)
    require(quality.get("gradient_tolerance_satisfied") == gradient_met and
            diagnostics.get("whitened_gradient_tolerance_satisfied") == gradient_met,
            "Objective-ftol must not be relabeled gradient-gtol convergence: " + name)
    for key in ["maxiter", "ftol", "gtol"]:
        require(diagnostics.get(key) == continuation[key], "Continuation budget/tolerance changed: " + name + "/" + key)
    require(diagnostics.get("baseline_maxiter") == amendment["warm_start"]["final_maxiter"],
            "Final warm-start budget changed: " + name)
    require(diagnostics.get("warmstart_recomputed_on_current_mask") is True and
            diagnostics.get("warmstart_mask_sha256") == diagnostics.get("training_data_sha256") and
            diagnostics.get("warmstart_mask_sha256") == diagnostics.get("warmstart_diagnostics", {}).get("training_data_sha256"),
            "Same-mask warm-start provenance failed: " + name)
    close(diagnostics.get("canonical_final_objective"), final, name + "/canonical_objective", rtol=1e-8, atol=1e-8)
    close(diagnostics.get("gradient_inf_norm"), gradient, name + "/gradient_coordinate_label")
    close(diagnostics.get("warmstart_to_final_objective_decrease"), initial - final, name + "/objective_decrease")
    require(finite(diagnostics.get("warmstart_whitening_prediction_max_abs"), name + "/warm_prediction_error", True) <= 1e-9,
            "Whitening changed warm-start predictions: " + name)
    warm_final = finite(diagnostics["warmstart_diagnostics"].get("final_objective"), name + "/warm_final_objective")
    warm_difference = finite(diagnostics.get("warmstart_whitening_objective_abs_difference"), name + "/warm_objective_error", True)
    require(warm_difference <= 1e-8 * max(1.0, abs(warm_final)), "Whitening changed warm-start objective: " + name)
    close(warm_difference, abs(initial - warm_final), name + "/warm_objective_error_consistency", atol=1e-10)
    history = diagnostics.get("objective_history_tail", [])
    require(isinstance(history, list) and history and len(history) <= 20, "Missing numerical history tail: " + name)
    previous = finite(history[-2 if len(history) > 1 else -1].get("objective"), name + "/previous_objective")
    close(history[-1].get("objective"), final, name + "/last_history_objective", atol=1e-8)
    close(diagnostics.get("last_objective_signed_delta"), final - previous, name + "/signed_delta", atol=1e-10)
    close(delta, abs(final - previous) / max(1.0, abs(previous), abs(final)), name + "/relative_delta", atol=1e-15)
    trace = diagnostics.get("objective_trace_sha256")
    require(isinstance(trace, str) and len(trace) == 64 and int(trace, 16) >= 0,
            "Missing full numerical trace digest: " + name)
    return {"status": "PASS_AMENDED_NUMERICAL_CRITERION", "usable": True, "converged": True,
            "criterion": "whitened_gtol" if gradient_met else "objective_ftol",
            "whitened_gradient_inf_norm": gradient, "canonical_gradient_inf_norm": canonical_gradient,
            "last_objective_relative_delta": delta, "initial_objective": initial,
            "final_objective": final, "iterations": diagnostics.get("iterations"),
            "optimizer_message": diagnostics.get("message")}


def audit_kernel(root, batch, inp, target, protocol_sha, ledger):
    directory = root / "results" / f"kernel_{batch}_D{inp}_Y{target}"
    relative = directory.relative_to(root).as_posix()
    completion = read_json(directory / "completion.json")
    require(completion.get("status") == "predictions_frozen_without_test_scores" and
            completion.get("test_targets_loaded") is False, "Kernel job incomplete or test access not excluded: " + relative)
    require(str(completion.get("batch")) == batch and completion.get("input_rep") == inp and
            completion.get("target_rep") == target and completion.get("protocol_sha256") == protocol_sha,
            "Kernel completion identity/protocol mismatch: " + relative)
    require(len(completion.get("models", [])) == len(KERNEL_MODELS) and
            set(completion["models"]) == set(KERNEL_MODELS), "Incomplete kernel model set")
    output_check = verify_outputs(root, directory, completion, "files", KERNEL_REQUIRED, ledger)
    input_manifest = read_json(directory / "input_manifest.json")
    require(input_manifest.get("protocol_sha256") == protocol_sha and input_manifest.get("input_rep") == inp and
            input_manifest.get("target_rep") == target and input_manifest.get("test_labels_loaded") is False,
            "Kernel start manifest mismatch")
    current = verify_source_hashes(completion["source_code_sha256"], ledger, prefix="code/")
    require(input_manifest["runner_sha256"] == current["code/run_kernel.py"] and
            input_manifest["core_sha256"] == current["code/atr_core.py"],
            "Kernel start/completion/current code hashes disagree")
    verify_input_hashes(input_manifest["files"], batch, ledger)
    require(set(read_json(directory / "selected.json")) == set(KERNEL_MODELS), "Kernel selected-model set incomplete")
    numeric = kernel_numerical_audit(read_json(directory / "numerical_audit.json"))
    trials = pd.read_csv(directory / "kernel_trials.csv")
    require("solver_residual" in trials and len(trials) > 0 and
            np.isfinite(trials.solver_residual.to_numpy(float)).all() and
            (trials.solver_residual.to_numpy(float) >= 0).all() and
            (trials.solver_residual.to_numpy(float) <= 1e-7).all(), "Kernel selection solver residual failed")
    for name in ["predictions.csv", "selected.json", "completion.json", "input_manifest.json",
                 "kernel_trials.csv", "HGB_trials.csv", "numerical_audit.json",
                 "inner_preprocessing_audit.json", "final_preprocessing_audit.json", "calibration.json"]:
        ledger.bind(relative + "/" + name, "final_kernel_prediction" if name == "predictions.csv" else "kernel_run_audit")
    return {"job": relative, **output_check, "numerical_audit": numeric,
            "source_hash_chain": "input manifest -> completion source hashes -> current bytes; all equal",
            "source_sha256": current, "input_manifest_filesystem_mtime_utc": file_time(directory / "input_manifest.json"),
            "completion_filesystem_mtime_utc": file_time(directory / "completion.json"),
            "runner_elapsed_seconds": completion.get("seconds"),
            "timestamp_note": "This runner did not record wall-clock start/end fields; filesystem mtimes are reported as such, not fabricated run timestamps."}


def audit_external(root, batch, inp, target, protocol, protocol_sha, amendment, amendment_sha, ledger):
    original = root / "results" / f"external_{batch}_D{inp}_Y{target}"
    directory = root / "results" / f"external_converged_{batch}_D{inp}_Y{target}"
    relative, original_relative = directory.relative_to(root).as_posix(), original.relative_to(root).as_posix()
    old = read_json(original / "completion.json")
    require(old.get("complete") is True and old.get("no_heldout_target_files_opened") is True and
            old.get("no_heldout_scores_computed") is True and old.get("protocol_sha256") == protocol_sha,
            "Original numerical-history job is incomplete or its target boundary differs")
    old_key = original_relative + "/completion.json"
    old_hash = ledger.bind(old_key, "original_numerical_history_completion_only",
                           amendment["original_run_completion_sha256"][old_key])
    history_check = verify_outputs(root, original, old, "outputs_sha256", EXTERNAL_REQUIRED, ledger)
    old_manifest = read_json(original / "run_manifest.json")
    require(old.get("run_manifest_sha256") == sha(original / "run_manifest.json"), "Original manifest digest mismatch")
    verify_source_hashes(old_manifest["code_sha256"], ledger)
    verify_input_hashes(old_manifest["input_sha256"], batch, ledger)
    completion = read_json(directory / "completion.json")
    require(completion.get("complete") is True and
            completion.get("status") == "COMPLETE_PREDICTIONS_WITH_EXPLICIT_OPTIMIZER_DIAGNOSTICS" and
            completion.get("no_heldout_target_files_opened") is True and completion.get("no_heldout_scores_computed") is True,
            "Amended external job is incomplete or its target-access boundary failed: " + relative)
    require(completion.get("protocol_sha256") == protocol_sha and completion.get("amendment_sha256") == amendment_sha,
            "Amended external completion protocol/amendment changed")
    output_check = verify_outputs(root, directory, completion, "outputs_sha256", EXTERNAL_REQUIRED, ledger)
    manifest_path = directory / "run_manifest.json"
    manifest = read_json(manifest_path)
    require(completion.get("run_manifest_sha256") == sha(manifest_path) and
            manifest.get("protocol_sha256") == protocol_sha and manifest.get("amendment_sha256") == amendment_sha and
            manifest.get("original_completion_sha256") == old_hash, "Amended run manifest chain failed")
    require(str(manifest.get("year")) == batch and manifest.get("input_rep") == inp and
            manifest.get("target_rep") == target and manifest.get("no_heldout_target_files_opened") is True and
            manifest.get("no_heldout_scores_computed") is True, "Amended run manifest identity failed")
    current = verify_source_hashes(manifest["code_sha256"], ledger)
    require(manifest["code_sha256"] == amendment["implementation_sha256"], "Amendment and run implementation manifests differ")
    require(manifest["input_sha256"] == old_manifest["input_sha256"], "Amendment changed scientific inputs")
    verify_input_hashes(manifest["input_sha256"], batch, ledger)
    start, finish = parse_time(completion["started_utc"]), parse_time(completion["finished_utc"])
    require(parse_time(amendment["created_utc"]) <= start <= finish <= datetime.now(timezone.utc),
            "Amendment/run timestamp chronology is inconsistent")
    require(parse_time(old["finished_utc"]) <= parse_time(amendment["created_utc"]),
            "Numerical amendment predates the original completed history it claims to bind")
    selected = read_json(directory / "selected.json")
    require(selected.get("complete_family_form_search") is True and selected.get("missing_family_forms") == [] and
            set(selected.get("expected_family_forms", [])) == set(EXTERNAL_FORMS) and
            set(selected.get("winners", {})) == set(EXTERNAL_FORMS), "External candidate selection is incomplete")
    require(selected.get("protocol_sha256") == protocol_sha and selected.get("amendment_sha256") == amendment_sha and
            selected.get("run_manifest_sha256") == sha(manifest_path), "External selection provenance mismatch")
    require(start <= parse_time(selected["selected_utc"]) <= finish, "External selection timestamp is outside its run")
    trials = pd.read_csv(directory / "trials.csv")
    expected_trials = amendment["configurations_per_job"]["total_original_candidates"]
    require(len(trials) == completion.get("n_trials") == expected_trials and
            set(trials.model) == set(EXTERNAL_FORMS) and not trials.duplicated(["model", "trial_index"]).any(),
            "External original candidate grid is incomplete or duplicated")
    for name, winner in selected["winners"].items():
        require(winner.get("error") is None and winner.get("quality", {}).get("usable") is True,
                "Selected external candidate is not usable")
        finite(winner.get("development_mse"), name + "/development_mse", True)
        trial_file = directory / "trial_diagnostics" / name / f"{winner['trial_index']:03d}.json"
        require(read_json(trial_file) == winner, "Selected candidate differs from its completion-bound trial record")
        candidates = []
        for trial in trials[trials.model.eq(name)].itertuples(index=False):
            record = read_json(directory / "trial_diagnostics" / name / f"{int(trial.trial_index):03d}.json")
            if record.get("quality", {}).get("usable") is True:
                candidates.append(record)
        require(candidates and min(candidates, key=lambda row: (row["development_mse"], canonical(row["config"]))) == winner,
                "External family/form winner was not selected by the frozen development rule")
    best = min(selected["winners"], key=lambda name: (selected["winners"][name]["development_mse"], name))
    require(selected.get("best_external_model") == completion.get("best_external_model") == best,
            "best_external is not the development-selected family/form")
    require(set(completion.get("final_models", {})) == set(EXTERNAL_FORMS), "Final external model set incomplete")
    quality = {}
    fitting_pairs = manifest["train_pairs"] + manifest["development_pairs"]
    old_selected = read_json(original / "selected.json")
    for name, record in completion["final_models"].items():
        quality[name] = external_quality(name, record, amendment, protocol, fitting_pairs)
        require(read_json(directory / "models" / (name + ".json")) == record["diagnostics"],
                "Saved final model diagnostics differ from completion: " + name)
        if name.startswith("NGMC_"):
            for suffix in [".npz", ".json"]:
                model_path = f"models/{name}{suffix}"
                require(completion["outputs_sha256"][model_path] == old["outputs_sha256"][model_path],
                        "NGMC coefficients/diagnostics were not reused unchanged")
            require(selected["winners"][name]["config"] == old_selected["winners"][name]["config"] and
                    selected["winners"][name]["development_mse"] == old_selected["winners"][name]["development_mse"],
                    "NGMC development selection changed during reuse")
    prediction = pd.read_csv(directory / "predictions.csv", usecols=["row_id", "model", "prediction"],
                              float_precision="round_trip")
    alias = prediction[prediction.model.eq("best_external")].sort_values("row_id")
    chosen = prediction[prediction.model.eq(best)].sort_values("row_id")
    require(np.array_equal(alias.row_id.to_numpy(), chosen.row_id.to_numpy()) and
            np.array_equal(alias.prediction.to_numpy(), chosen.prediction.to_numpy()),
            "best_external predictions differ from its development-selected model")
    for name in ["predictions.csv", "selected.json", "completion.json", "run_manifest.json", "trials.csv",
                 "preprocessing/inner_train.json", "preprocessing/train_plus_development.json",
                 *(f"models/{model}.json" for model in EXTERNAL_FORMS)]:
        ledger.bind(relative + "/" + name, "final_external_prediction" if name == "predictions.csv" else "external_run_audit")
    return {"job": relative, **output_check, "final_model_quality": quality, "best_external_model": best,
            "started_utc": completion["started_utc"], "selected_utc": selected["selected_utc"],
            "finished_utc": completion["finished_utc"], "source_sha256": current,
            "source_hash_chain": "start run_manifest code hashes -> completion-bound manifest; hashed runner verifies source equality before completion -> current bytes",
            "original_history": {"completion": old_key, "sha256": old_hash, **history_check},
            "NGMC_note": "Two NGMC forms meet preserved usability criteria; no stationary-gradient convergence is claimed."}


def audit_global_sources(root, protocol, protocol_sha, amendment, amendment_sha, ledger):
    for name, expected in protocol["inputs_sha256"].items():
        ledger.bind(name, "protocol_input_manifest_or_split", expected)
    verify_source_hashes(amendment["implementation_sha256"], ledger)
    adapter_path = "external_models/ADAPTER_MANIFEST.json"
    ledger.bind(adapter_path, "external_adapter_manifest")
    adapter = read_json(root / adapter_path)
    for record in adapter["files"]:
        name = "external_models/" + record["path"]
        ledger.bind(name, "published_algorithm_adapter_or_validation", record["sha256"])
        require((root / name).stat().st_size == record["size_bytes"], "Adapter manifest size mismatch")
    for name in ["external_models/validation_report.json", "external_models/validation_report_pre_real.json"]:
        require(read_json(root / name).get("all_checks_passed") is True, "External adapter validation did not pass")
    validation = amendment["validation_report"]
    ledger.bind(validation["path"], "whitening_synthetic_validation", validation["sha256"])
    require(validation.get("all_checks_passed") is True and
            read_json(root / validation["path"]).get("all_checks_passed") is True, "Whitening validation did not pass")
    equivalence_path = "audits/kernel_equivalence.json"
    ledger.bind(equivalence_path, "kernel_equivalence_audit")
    equivalence = read_json(root / equivalence_path)
    require(equivalence.get("status") == "PASS" and equivalence.get("heldout_targets_opened") is False and
            equivalence.get("protocol_sha256") == protocol_sha, "Kernel equivalence audit did not pass")
    verify_source_hashes(equivalence["source_sha256"], ledger, prefix="code/")
    verify_input_hashes(equivalence["input_sha256"], str(equivalence["data_batch"]), ledger)
    require(finite(equivalence.get("maximum_model_comparison_error"), "kernel_equivalence_max", True) <=
            finite(equivalence.get("tolerance"), "kernel_equivalence_tolerance", True), "Kernel equivalence tolerance exceeded")
    optional_audits = ["audits/whitening_independent_review.json", "audits/optimization_amendment_parent_seal.json"]
    for name in optional_audits:
        if not (root / name).is_file():
            continue
        ledger.bind(name, "numerical_review_provenance")
        audit = read_json(root / name)
        if name.endswith("parent_seal.json"):
            require(audit.get("amendment_sha256") == amendment_sha and audit.get("parent_protocol_sha256") == protocol_sha and
                    audit.get("all_implementation_and_original_run_hashes_match") is True and
                    audit.get("test_target_files_absent") is True, "Parent numerical amendment seal mismatch")
        else:
            require(audit.get("status") == "PASS_MATHEMATICAL_PARAMETERIZATION", "Independent whitening review failed")
            ledger.verify(audit["tested_source"], audit["tested_source_sha256"])
    for name in ["code/score_frozen.py", "code/scoring_spec.json", "code/scoring_self_test.json",
                 "parp_data/extract_test_targets.py", "code/seal_predictions.py"]:
        ledger.bind(name, "frozen_scoring_or_target_boundary_source")
    require(sha(__file__) == ledger.files["code/seal_predictions.py"], "Invoked sealer differs from root source")
    spec, test = read_json(root / "code/scoring_spec.json"), read_json(root / "code/scoring_self_test.json")
    require(spec.get("status") == "frozen_before_target_unblinding" and spec.get("test_target_values_read") == 0 and
            spec.get("test_target_files_absent_at_freeze") is True and spec.get("protocol_sha256") == protocol_sha and
            spec.get("score_code_sha256") == ledger.files["code/score_frozen.py"] and
            spec.get("models") == MODELS, "Scoring specification was not frozen for this implementation")
    require(test.get("status") == "PASS" and test.get("score_code_sha256") == ledger.files["code/score_frozen.py"] and
            test.get("real_targets_opened") is False and test.get("real_predictions_opened") is False,
            "Synthetic scoring self-test is absent or from different code")
    for name, expected in spec["current_input_sha256"].items():
        ledger.verify(name, expected)
    for batch in BATCHES:
        ledger.bind(f"parp_data/{batch}/data/access_audit.json", "input_target_access_audit")
        ledger.bind(f"parp_data/{batch}/data/normalization.json", "frozen_endpoint_normalization")
    for name in ["code/rebuild_rna.py", "code/prepare_refit.py", "code/fetch_sources.py",
                 "code/refit_all.py", "code/compact_evidence.py"]:
        if (root / name).is_file():
            ledger.bind(name, "portable_reproduction_or_packaging_tool")
    portable_name = "audits/portable_input_rebuild.json"
    if (root / portable_name).is_file():
        ledger.bind(portable_name, "portable_input_only_reconstruction_audit_not_a_second_model_fit")
    for name in ["provenance/optimization_amendment_01.original.json",
                 "provenance/optimization_amendment_01.original.sha256"]:
        if (root / name).is_file():
            ledger.bind(name, "original_numerical_amendment_preserved_for_reproduction")
    return {"kernel_equivalence": "PASS", "external_adapter_validation": "PASS",
            "whitened_objective_validation": "PASS", "scoring_self_test": "PASS",
            "scoring_spec_frozen_at_utc": spec["created_at_utc"]}


def build_candidate(root):
    require_unblinded_outputs_absent(root)
    # Fail fast if any of the required eight final completions is not present.
    required_completions = [root / "results" / f"{prefix}_{batch}_D{inp}_Y{target}" / "completion.json"
                            for batch in BATCHES for inp, target in DIRECTIONS
                            for prefix in ["kernel", "external_converged"]]
    missing = [str(path.relative_to(root)) for path in required_completions if not path.is_file()]
    require(not missing, "All eight final runs must complete before sealing. Missing: " + ", ".join(missing))
    ledger = Ledger(root)
    protocol_name = "protocol/experiment_protocol.json"
    protocol_sha = ledger.bind(protocol_name, "parent_scientific_protocol")
    ledger.bind("protocol/experiment_protocol.sha256", "parent_protocol_digest")
    require((root / "protocol/experiment_protocol.sha256").read_text().split()[0] == protocol_sha,
            "Original scientific protocol hash changed")
    protocol = read_json(root / protocol_name)
    amendment_name = "protocol/optimization_amendment_01.json"
    amendment_sha = ledger.bind(amendment_name, "pre_test_numerical_amendment")
    ledger.bind("protocol/optimization_amendment_01.sha256", "numerical_amendment_digest")
    require((root / "protocol/optimization_amendment_01.sha256").read_text().split()[0] == amendment_sha,
            "Numerical amendment hash mismatch")
    amendment = read_json(root / amendment_name)
    require(amendment.get("parent_protocol_sha256") == protocol_sha and amendment.get("no_test_access_assertion") is True,
            "Numerical amendment parent/target boundary mismatch")
    expected_history = {f"results/external_{batch}_D{inp}_Y{target}/completion.json"
                        for batch in BATCHES for inp, target in DIRECTIONS}
    require(set(amendment["original_run_completion_sha256"]) == expected_history,
            "Numerical amendment must bind all four original external jobs")
    global_audits = audit_global_sources(root, protocol, protocol_sha, amendment, amendment_sha, ledger)
    jobs = []
    for batch in BATCHES:
        for inp, target in DIRECTIONS:
            jobs.append(audit_kernel(root, batch, inp, target, protocol_sha, ledger))
            jobs.append(audit_external(root, batch, inp, target, protocol, protocol_sha, amendment, amendment_sha, ledger))
    expected_predictions = {f"results/{prefix}_{batch}_D{inp}_Y{target}/predictions.csv"
                            for batch in BATCHES for inp, target in DIRECTIONS
                            for prefix in ["kernel", "external_converged"]}
    prediction_like = set()
    for name in ledger.files:
        if Path(name).suffix.lower() == ".csv":
            with (root / name).open(newline="") as stream:
                header = set(next(csv.reader(stream)))
            if {"row_id", "model", "prediction"} <= header:
                prediction_like.add(name)
    require(prediction_like == expected_predictions, "Only eight final outer-prediction CSVs may enter the gate")
    ledger.recheck_all()
    require_unblinded_outputs_absent(root)
    created = utc_now()
    require(parse_time(global_audits["scoring_spec_frozen_at_utc"]) <= parse_time(created),
            "Scoring specification timestamp is in the future")
    candidate = {
        "status": "frozen", "created_utc": created, "protocol_sha256": protocol_sha,
        "amendment_sha256": amendment_sha,
        "models_by_job": {f"{batch}_D{inp}_Y{target}": MODELS for batch in BATCHES for inp, target in DIRECTIONS},
        "files": dict(sorted(ledger.files.items())), "file_roles": dict(sorted(ledger.roles.items())),
        "global_numerical_audits": global_audits, "final_run_audits": jobs,
        "source_chronology": {
            "protocol_created_utc": protocol.get("created_utc"),
            "numerical_amendment_created_utc": amendment.get("created_utc"),
            "scoring_spec_created_utc": global_audits["scoring_spec_frozen_at_utc"],
            "prediction_seal_created_utc": created,
            "note": "Local recorded timestamps and hash chains; not an external preregistration or trusted timestamp service.",
        },
        "target_access": {"heldout_target_files_opened": False, "heldout_target_values_read": 0,
                          "raw_count_files_opened": False, "scoring_targets_directories_absent": True},
        "numeric_policy": "Amended EMF/KEMF convergence criterion required. NGMC has preserved fixed-budget usability, explicitly not stationary-gradient convergence.",
        "original_external_history": "Only original completion JSONs are direct seal files. Every original completion-bound output was rehashed, including NGMC artifacts reused unchanged.",
        "all_completion_bound_outputs_verified": True,
        "verified_files_count_including_indirect_outputs": len(ledger.verified),
        "gate_validation": "Candidate passed original validate_seal before atomic installation; no target extraction executed.",
        "seal_code_sha256": sha(__file__),
    }
    return candidate, ledger


def seal(root, check_only=False):
    candidate, ledger = build_candidate(root)
    path = root / "parp_data/extract_test_targets.py"
    spec = importlib.util.spec_from_file_location("parpi_gate_for_prediction_seal", path)
    require(spec is not None and spec.loader is not None, "Cannot load original target gate")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    final = root / "predictions_frozen.json"
    # The original gate requires this exact basename, so use a temporary parent
    # directory instead of a differently named candidate file.
    with tempfile.TemporaryDirectory(prefix="prediction_seal_validation_", dir=root) as temporary:
        staged = Path(temporary) / "predictions_frozen.json"
        staged.write_text(json.dumps(candidate, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        gate, _ = module.validate_seal(root, staged)
        require(gate.get("status") == "PASS" and gate.get("heldout_target_values_read_by_gate") == 0,
                "Original target gate did not pass without target access")
        ledger.recheck_all()
        require_unblinded_outputs_absent(root)
        digest = sha(staged)
        require(digest == gate["prediction_seal_sha256"], "Staged seal changed after gate validation")
        if not check_only:
            # Hard-link creation is atomic and fails if the destination exists;
            # unlike replace(), it can never overwrite a concurrently created seal.
            os.link(staged, final)
            with final.open("rb") as stream:
                os.fsync(stream.fileno())
    result = {"status": "CHECK_ONLY_PASS_NO_SEAL_WRITTEN" if check_only else "PREDICTIONS_FROZEN",
              "root": str(root), "prediction_seal_sha256": digest,
              "protocol_sha256": candidate["protocol_sha256"], "amendment_sha256": candidate["amendment_sha256"],
              "final_jobs": 8, "models_per_direction_job": len(MODELS),
              "direct_frozen_files": len(candidate["files"]),
              "all_completion_bound_outputs_verified": True, "target_gate_status": "PASS",
              "heldout_target_values_read": 0}
    print(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    seal(args.root.resolve(), check_only=args.check_only)


if __name__ == "__main__":
    main()
