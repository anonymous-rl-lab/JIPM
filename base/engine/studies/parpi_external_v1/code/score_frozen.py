#!/usr/bin/env python3
"""Score frozen PARPi predictions only after the independent target gate.

Pre-unblinding validation, using synthetic arrays only::

    python code/score_frozen.py --self-test

Post-gate scoring, after both batches have been decoded by the gate script::

    python code/score_frozen.py --score --root . --output results/frozen_scores

Offline rescoring of a released capsule, without raw counts or full RNA::

    python code/score_frozen.py --offline-rescore --root . \
        --offline-manifest offline_rescore_manifest.json --output rescored

Offline mode checks released prediction/target bytes and metadata against the
original prediction seal, unblinding audits, and release manifest. It does not
reexecute or claim to pass the original target-access gate.

Prediction paths come from predictions_frozen.json, including the final
external_converged directories if they are the frozen predictions. The full
14-model, two-batch, two-direction scope is mandatory. No model is reselected.
The matched ATR78 cohort is fixed in code/scoring_spec.json before unblinding.
Its results are secondary; they do not replace the full RNA>=100 cohort.

The paired gene-node bootstrap is conditional on the frozen fitted predictors.
It resamples actual observed endpoint genes within each batch/group/cohort,
weights each pair by multiplicity_i * multiplicity_j, and shares weights across
all models and both directions. Two-direction loss is first averaged per pair.
No independent-pair interval, model refitting, cross-batch pooling, or
multiple-comparison correction is performed. All intervals are percentile
intervals. Empty induced-graph draws are discarded, regenerated, and counted.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd
import scipy
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
MODELS = [
    "PaD", "strong_additive", "ordinary_joint", "PaD_ATR_locked", "D_HGB",
    "natural", "calibrated_natural", "EMF_b_raw_endpoint",
    "EMF_b_natural_transport_residual", "KEMF_b_raw_endpoint",
    "KEMF_b_natural_transport_residual", "NGMC_raw_endpoint",
    "NGMC_natural_transport_residual", "best_external",
]
BATCHES = ["2023", "2022"]
DIRECTIONS = [(1, 2), (2, 1)]
GROUPS = ["primary_pair_test", "strict_gene_test", "bridge_secondary_only"]
COHORTS = ["full_RNA100", "matched_ATR78_secondary"]
DRAW_COUNT = 2000
BOOTSTRAP_SEED = 20261130
PREDICTION_COLUMNS = {
    "row_id", "pair_id", "hgnc_a", "hgnc_b", "group", "model", "prediction",
    "input_rep", "target_rep", "batch",
}
IDENTITY_COLUMNS = ["pair_id", "hgnc_a", "hgnc_b", "group"]
CONDITIONAL_SCOPE = (
    "Conditional on the frozen fitted predictors and observed cohort; "
    "paired gene-node percentile interval. It excludes model-selection, "
    "refitting, source-study, and cross-laboratory uncertainty."
)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n")


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def require(condition, message: str) -> None:
    if not condition:
        raise ValueError(message)


def direction_name(input_rep: int, target_rep: int) -> str:
    return f"D{input_rep}_Y{target_rep}"


def correlations(observed, predicted) -> dict:
    """Return explicit NA reasons; never silently drop missing observations."""
    y = np.asarray(observed, dtype=float)
    p = np.asarray(predicted, dtype=float)
    require(y.ndim == p.ndim == 1 and y.shape == p.shape,
            "Correlation inputs must be equal-length vectors")
    result = {"pearson": None, "spearman": None}
    if not np.isfinite(y).all() or not np.isfinite(p).all():
        reason = "NA_nonfinite_input_no_rows_dropped"
    elif len(y) < 2:
        reason = "NA_fewer_than_two_pairs"
    elif np.ptp(y) == 0 and np.ptp(p) == 0:
        reason = "NA_constant_target_and_prediction"
    elif np.ptp(y) == 0:
        reason = "NA_constant_target"
    elif np.ptp(p) == 0:
        reason = "NA_constant_prediction"
    else:
        reason = None
    if reason:
        result.update(pearson_status=reason, spearman_status=reason)
        return result

    def pearson(x, z):
        xc, zc = x - np.mean(x), z - np.mean(z)
        xc, zc = xc / np.max(np.abs(xc)), zc / np.max(np.abs(zc))
        value = float(np.dot(xc, zc) / np.sqrt(np.dot(xc, xc) * np.dot(zc, zc)))
        return float(np.clip(value, -1.0, 1.0)) if np.isfinite(value) else None

    result["pearson"] = pearson(y, p)
    # Average ranks are the usual tie convention for Spearman correlation.
    result["spearman"] = pearson(rankdata(y, method="average"),
                                 rankdata(p, method="average"))
    for metric in ["pearson", "spearman"]:
        result[f"{metric}_status"] = ("OK" if result[metric] is not None
                                       else "NA_nonfinite_computation")
    return result


def weighted_node_block(values, a, b, multiplicities):
    """Compute one explicit node-draw block; return only nonempty draws."""
    weights = multiplicities[:, a].astype(float) * multiplicities[:, b]
    totals = weights.sum(axis=1)
    valid = totals > 0
    means = (weights[valid] @ values) / totals[valid, None]
    return means, valid, totals


def node_bootstrap_means(values, gene_a, gene_b, draws=DRAW_COUNT,
                         seed=BOOTSTRAP_SEED, block_size=64):
    """Shared draws, equivalent to sampling N endpoint genes N times with replacement."""
    v = np.asarray(values, dtype=float)
    ga, gb = np.asarray(gene_a, dtype=str), np.asarray(gene_b, dtype=str)
    require(v.ndim == 2 and len(v) == len(ga) == len(gb) and len(v) > 0,
            "Bootstrap needs a nonempty pair-by-loss matrix")
    require(np.isfinite(v).all(), "Bootstrap losses must all be finite")
    require(draws > 0 and block_size > 0, "Invalid bootstrap draw count or block size")
    genes = np.unique(np.r_[ga, gb])
    lookup = {gene: i for i, gene in enumerate(genes)}
    a = np.array([lookup[gene] for gene in ga], dtype=int)
    b = np.array([lookup[gene] for gene in gb], dtype=int)
    require(len(genes) >= 2 and np.all(a != b), "Self-pairs are outside this bootstrap")
    unordered = {tuple(sorted((int(i), int(j)))) for i, j in zip(a, b)}
    require(len(unordered) == len(v), "Pair duplication would duplicate resampling units")
    rng = np.random.default_rng(seed)
    output = np.empty((draws, v.shape[1]), dtype=float)
    done, discarded, attempted = 0, 0, 0
    minimum_total, maximum_total = float("inf"), 0.0
    draw_digest = hashlib.sha256()
    while done < draws:
        count = min(block_size, draws - done)
        nodes = rng.multinomial(len(genes), np.full(len(genes), 1.0 / len(genes)),
                                size=count)
        draw_digest.update(np.asarray(nodes, dtype="<i8").tobytes(order="C"))
        means, valid, totals = weighted_node_block(v, a, b, nodes)
        attempted += count
        discarded += int((~valid).sum())
        require(discarded <= max(10000, 100 * draws),
                "Too many zero-total-weight draws; no interval produced")
        if len(means):
            minimum_total = min(minimum_total, float(totals[valid].min()))
            maximum_total = max(maximum_total, float(totals[valid].max()))
            output[done:done + len(means)] = means
            done += len(means)
    require(np.isfinite(output).all(), "Nonfinite bootstrap output")
    diagnostics = {
        "status": "OK", "requested_valid_draws": int(draws),
        "retained_valid_draws": int(done), "seed": int(seed),
        "rng": "numpy.random.Generator(PCG64)", "numpy_version": np.__version__,
        "attempted_draws": int(attempted),
        "zero_total_weight_draws_discarded": int(discarded),
        "zero_weight_policy": f"Discard and regenerate until exactly {draws} valid draws; counts reported",
        "n_pairs": int(len(v)), "n_gene_nodes": int(len(genes)),
        "gene_nodes_sorted": genes.tolist(),
        "multiplicity_sampling": "Multinomial(N, [1/N]*N), equivalent to N nodes sampled with replacement",
        "pair_weight": "multiplicity_i * multiplicity_j",
        "weight_denominator": "Sum of pair weights on actual observed edges in this group/cohort",
        "minimum_retained_weight_total": minimum_total,
        "maximum_retained_weight_total": maximum_total,
        "attempted_multiplicities_sha256": draw_digest.hexdigest(),
        "same_weights_all_models_and_directions": True,
        "two_direction_aggregation": "Average the two squared losses per pair before any averaging or bootstrap",
        "conditional_scope": CONDITIONAL_SCOPE,
    }
    return output, diagnostics


def relative_mse_improvement(candidate, comparator):
    c, b = np.asarray(candidate, dtype=float), np.asarray(comparator, dtype=float)
    require(c.shape == b.shape, "Improvement arrays must have the same shape")
    result = np.full(c.shape, np.nan, dtype=float)
    valid = np.isfinite(c) & np.isfinite(b) & (b > 0)
    np.divide(100.0 * (b - c), b, out=result, where=valid)
    return result


def percentile_interval(values):
    values = np.asarray(values, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        return None, None
    lo, hi = np.quantile(values, [0.025, 0.975], method="linear")
    return float(lo), float(hi)


def summarize_subset(meta, predictions, outcomes, batch, group, cohort):
    """Return scores and paired contrasts without altering predictions or cohort."""
    n = len(meta)
    require(predictions.shape == (2, n, len(MODELS)), "Unexpected prediction cube shape")
    require(outcomes.shape == (2, n), "Unexpected target matrix shape")
    require(np.isfinite(predictions).all() and np.isfinite(outcomes).all(),
            "Nonfinite input: no target-based exclusions are allowed")
    with np.errstate(over="raise", invalid="raise"):
        squared = (predictions - outcomes[:, :, None]) ** 2
        absolute = np.abs(predictions - outcomes[:, :, None])
    # A pair is one resampling unit, even though it has two prediction directions.
    pair_mean_squared = squared.mean(axis=0)
    pair_mean_absolute = absolute.mean(axis=0)
    n_nodes = len(set(meta.hgnc_a) | set(meta.hgnc_b))
    base = {"batch": str(batch), "group": group, "cohort": cohort,
            "n_pairs": int(n), "n_gene_nodes": int(n_nodes),
            "analysis_role": ("primary" if str(batch) == "2023" and
                              group == "primary_pair_test" and cohort == "full_RNA100"
                              else "secondary")}
    directional, averaged, contrasts = [], [], []
    for d, (inp, target) in enumerate(DIRECTIONS):
        for m, model in enumerate(MODELS):
            directional.append({
                **base, "direction": direction_name(inp, target),
                "input_rep": inp, "target_rep": target, "model": model,
                "n_predictions": int(n),
                "mse": float(squared[d, :, m].mean()) if n else None,
                "mae": float(absolute[d, :, m].mean()) if n else None,
                "metric_status": "OK" if n else "NA_empty_prespecified_subset",
                **correlations(outcomes[d], predictions[d, :, m]),
            })
    for m, model in enumerate(MODELS):
        averaged.append({
            **base, "direction": "mean_two_directions", "model": model,
            "n_predictions": int(2 * n), "directions_per_pair": 2,
            "mse": float(pair_mean_squared[:, m].mean()) if n else None,
            "mae": float(pair_mean_absolute[:, m].mean()) if n else None,
            "metric_status": "OK" if n else "NA_empty_prespecified_subset",
            "aggregation": "Mean of per-pair mean loss over D1_Y2 and D2_Y1; predictions are not averaged",
            "correlation_status": "Not computed for a mean of losses; see directional correlations",
        })
    labels = [direction_name(*x) for x in DIRECTIONS] + ["mean_two_directions"]
    loss_matrices = [squared[0], squared[1], pair_mean_squared]
    if n:
        # All 42 columns are passed together, forcing identical node weights.
        values = np.concatenate(loss_matrices, axis=1)
        boot, diagnostics = node_bootstrap_means(values, meta.hgnc_a, meta.hgnc_b)
        diagnostics["column_order"] = [f"{d}/{m}" for d in labels for m in MODELS]
    else:
        boot = None
        diagnostics = {"status": "NA_empty_prespecified_subset", "n_pairs": 0,
                       "n_gene_nodes": 0, "requested_valid_draws": DRAW_COUNT,
                       "retained_valid_draws": 0, "seed": BOOTSTRAP_SEED,
                       "zero_total_weight_draws_discarded": 0}
    for d, label in enumerate(labels):
        for j, comparator in enumerate(MODELS):
            if comparator == "PaD":
                continue
            c = loss_matrices[d][:, MODELS.index("PaD")]
            b = loss_matrices[d][:, j]
            point_c = float(c.mean()) if n else None
            point_b = float(b.mean()) if n else None
            relative = (float(relative_mse_improvement(np.array(point_c), np.array(point_b)))
                        if n and point_b > 0 else None)
            record = {
                **base, "direction": label, "candidate": "PaD", "comparator": comparator,
                "metric": "MSE", "candidate_mse": point_c, "comparator_mse": point_b,
                "absolute_mse_improvement": point_b - point_c if n else None,
                "relative_mse_improvement_pct": relative,
                "relative_point_status": ("OK" if relative is not None else
                                          "NA_empty_subset" if not n else "NA_zero_comparator_mse"),
                "pair_benefit_fraction": float((b > c).mean()) if n else None,
                "absolute_ci95_low": None, "absolute_ci95_high": None,
                "relative_ci95_low_pct": None, "relative_ci95_high_pct": None,
                "absolute_ci_status": "NA_empty_subset", "relative_ci_status": "NA_empty_subset",
                "relative_bootstrap_draws_with_zero_comparator_mse": 0,
                "bootstrap_valid_draws": DRAW_COUNT if n else 0,
                "bootstrap_seed": BOOTSTRAP_SEED,
                "zero_total_weight_draws_discarded": diagnostics["zero_total_weight_draws_discarded"],
                "positive_improvement_means": "PaD has smaller MSE",
                "relative_formula": "100 * (comparator_MSE - PaD_MSE) / comparator_MSE",
                "interval_method": "95% percentile; numpy quantile method=linear",
                "multiple_comparison_adjustment": "None; all prespecified contrasts reported",
                "interval_scope": CONDITIONAL_SCOPE,
            }
            if n:
                cb = boot[:, d * len(MODELS) + MODELS.index("PaD")]
                bb = boot[:, d * len(MODELS) + j]
                record["absolute_ci95_low"], record["absolute_ci95_high"] = percentile_interval(bb - cb)
                record["absolute_ci_status"] = "OK"
                zero = int((bb <= 0).sum())
                record["relative_bootstrap_draws_with_zero_comparator_mse"] = zero
                if zero:
                    # Dropping these draws would silently change the relative estimand.
                    record["relative_ci_status"] = "NA_zero_comparator_mse_in_bootstrap_draws"
                else:
                    low, high = percentile_interval(relative_mse_improvement(cb, bb))
                    record["relative_ci95_low_pct"] = low
                    record["relative_ci95_high_pct"] = high
                    record["relative_ci_status"] = "OK" if low is not None else "NA_nonfinite_relative_improvement"
            contrasts.append(record)
    return directional, averaged, contrasts, {**base, **diagnostics}


def load_gate_module(root):
    path = root / "parp_data/extract_test_targets.py"
    spec = importlib.util.spec_from_file_location("parpi_target_gate_for_scoring", path)
    require(spec is not None and spec.loader is not None, "Cannot import the target gate")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_scoring_spec(root, protocol_hash, hashes, verify_current_inputs):
    """Verify frozen scoring rules; only full mode needs original input metadata."""
    required_frozen = ["code/score_frozen.py", "code/scoring_spec.json",
                       "code/scoring_self_test.json", "parp_data/extract_test_targets.py"]
    for name in required_frozen:
        require(name in hashes and sha(root / name) == hashes[name],
                "Scoring source/specification/self-test/gate must match the pre-unblinding seal: " + name)
    require(sha(__file__) == hashes["code/score_frozen.py"], "Invoked scoring source differs from frozen source")
    spec = json.loads((root / "code/scoring_spec.json").read_text())
    require(spec["status"] == "frozen_before_target_unblinding", "Scoring specification was not frozen")
    require(spec["protocol_sha256"] == protocol_hash, "Scoring specification protocol mismatch")
    require(spec["score_code_sha256"] == sha(__file__), "Scoring specification source mismatch")
    require(spec["models"] == MODELS and spec["batches"] == BATCHES and spec["groups"] == GROUPS,
            "Scoring scope changed after specification freeze")
    require(spec["directions"] == [list(x) for x in DIRECTIONS], "Scoring directions changed")
    require(spec["cohorts"] == COHORTS and spec["bootstrap_draws"] == DRAW_COUNT and
            spec["bootstrap_seed"] == BOOTSTRAP_SEED, "Cohort or bootstrap specification changed")
    matched = spec["matched_ATR78"]["hgnc_ids"]
    require(len(matched) == len(set(matched)) == 78, "Matched ATR78 list is invalid")
    if verify_current_inputs:
        for name, expected in spec["current_input_sha256"].items():
            require(sha(root / name) == expected, "Frozen matching input changed: " + name)
            hashes[name] = expected
    test_report = json.loads((root / "code/scoring_self_test.json").read_text())
    require(test_report["status"] == "PASS" and test_report["score_code_sha256"] == sha(__file__) and
            test_report["real_targets_opened"] is False,
            "Missing successful synthetic self-test of this exact scorer")
    return spec


def preflight(root, seal_path):
    """Check all seals/audits before parsing the first test target value."""
    gate_module = load_gate_module(root)
    gate, _ = gate_module.validate_seal(root, seal_path)
    hashes = dict(gate["frozen_artifact_sha256"])
    spec = validate_scoring_spec(root, gate["protocol_sha256"], hashes, verify_current_inputs=True)

    frames = []
    prediction_files = []
    # Select final prediction tables by schema from the seal, not directory prefix.
    for name in gate["frozen_artifact_sha256"]:
        path = root / name
        if path.suffix.lower() != ".csv":
            continue
        columns = set(pd.read_csv(path, nrows=0).columns)
        if not PREDICTION_COLUMNS <= columns:
            continue
        frame = pd.read_csv(path, dtype={"batch": str}, float_precision="round_trip")
        frame["_prediction_file"] = name
        frames.append(frame)
        prediction_files.append(name)
    require(frames, "No frozen prediction files")
    predictions = pd.concat(frames, ignore_index=True)
    # validate_seal checked complete coverage/identity and forbids duplicate keys.
    require(set(predictions.model) == set(MODELS), "Unexpected frozen model set")
    require(not predictions.duplicated(["batch", "input_rep", "target_rep", "model", "row_id"]).any(),
            "Duplicate prediction keys")
    require(np.isfinite(predictions.prediction.to_numpy(float)).all(), "Nonfinite prediction")

    features = {}
    for batch in BATCHES:
        name = f"parp_data/{batch}/data/eligible_features.csv"
        features[batch] = pd.read_csv(root / name).query("group in @GROUPS").sort_values("row_id")
        require(features[batch].row_id.is_unique, "Duplicate eligible row identity")
        hashes[name] = sha(root / name)
        out = root / "parp_data" / batch / "scoring_targets"
        audit_path = out / "unblinding_audit.json"
        archived_gate_path = out / "prediction_gate.json"
        audit = json.loads(audit_path.read_text())
        archived_gate = json.loads(archived_gate_path.read_text())
        require(audit["status"] == "PASS" and str(audit["batch"]) == batch,
                "Invalid target-unblinding audit for " + batch)
        require(audit["prediction_seal_sha256"] == gate["prediction_seal_sha256"],
                "Targets were decoded under a different prediction seal")
        require(audit["code_sha256"] == hashes["parp_data/extract_test_targets.py"],
                "Targets were decoded by a different gate source")
        for key in ["status", "protocol_sha256", "prediction_seal_sha256", "frozen_artifact_sha256", "jobs"]:
            require(archived_gate[key] == gate[key], "Archived target gate does not match current seal: " + key)
        target_name = f"parp_data/{batch}/scoring_targets/test_targets.csv"
        expected = audit["targets_sha256"]["test_targets.csv"]
        require(sha(root / target_name) == expected, "Target table changed since gated extraction")
        hashes[target_name] = expected
        hashes[audit_path.relative_to(root).as_posix()] = sha(audit_path)
        hashes[archived_gate_path.relative_to(root).as_posix()] = sha(archived_gate_path)
    hashes[seal_path.relative_to(root).as_posix()] = gate["prediction_seal_sha256"]
    return gate, spec, predictions, features, hashes, prediction_files


def offline_preflight(root, seal_path, manifest_path):
    """Validate released bytes, without attempting the original full-data gate."""
    manifest = json.loads(manifest_path.read_text())
    require(manifest["status"] == "released_frozen_scoring_inputs_not_a_new_gate",
            "Expected the manifest produced by a completed full-gate scoring run")
    require(manifest["score_code_sha256"] == sha(__file__), "Offline manifest scorer mismatch")
    hashes = dict(manifest["files_sha256"])
    for name, expected in hashes.items():
        path = (root / name).resolve()
        require(path.is_relative_to(root), "Offline input path escapes capsule")
        require(path.is_file() and sha(path) == expected, "Offline input missing or changed: " + name)
    seal_name = seal_path.relative_to(root).as_posix()
    require(seal_name in hashes and sha(seal_path) == manifest["original_prediction_seal_sha256"],
            "Original prediction seal bytes do not match release manifest")
    seal = json.loads(seal_path.read_text())
    require(seal["status"] == "frozen", "Original prediction seal is not frozen")
    original_hashes = {name: value if isinstance(value, str) else value["sha256"]
                       for name, value in seal["files"].items()}
    # Verify each scoring source against both the original seal and release manifest.
    required_sources = ["code/score_frozen.py", "code/scoring_spec.json",
                        "code/scoring_self_test.json", "parp_data/extract_test_targets.py"]
    for name in required_sources:
        require(name in hashes and hashes[name] == original_hashes.get(name),
                "Released scoring source was not in the original prediction seal: " + name)
    spec = validate_scoring_spec(root, seal["protocol_sha256"], hashes, verify_current_inputs=False)
    expected_jobs = {f"{batch}_D{inp}_Y{target}" for batch in BATCHES for inp, target in DIRECTIONS}
    require(set(seal["models_by_job"]) == expected_jobs, "Original seal job set changed")
    for job, names in seal["models_by_job"].items():
        require(len(names) == len(MODELS) and set(names) == set(MODELS), "Original sealed model set changed: " + job)
    prediction_files = manifest["prediction_files_from_seal"]
    require(prediction_files and len(prediction_files) == len(set(prediction_files)),
            "Offline prediction list must be nonempty and unique")
    frames = []
    for name in prediction_files:
        require(name in hashes and hashes[name] == original_hashes.get(name),
                "Prediction bytes do not match original seal: " + name)
        frame = pd.read_csv(root / name, dtype={"batch": str}, float_precision="round_trip")
        require(PREDICTION_COLUMNS <= set(frame.columns), "Released prediction schema incomplete")
        require(not {"target", "outcome", "rep1_target", "rep2_target", "squared_loss", "absolute_loss"} &
                set(frame.columns), "Released prediction table contains outcomes")
        frame["_prediction_file"] = name
        frames.append(frame)
    predictions = pd.concat(frames, ignore_index=True)
    require(set(predictions.batch) == set(BATCHES) and set(predictions.model) == set(MODELS),
            "Released prediction batch/model scope differs")
    require(predictions.input_rep.isin([1, 2]).all() and
            (predictions.input_rep + predictions.target_rep).eq(3).all(), "Released prediction direction invalid")
    require(not predictions.duplicated(["batch", "input_rep", "target_rep", "model", "row_id"]).any(),
            "Duplicate released prediction keys")
    require(np.isfinite(predictions.prediction.to_numpy(float)).all(), "Nonfinite released prediction")
    features, job_coverage = {}, {}
    for batch in BATCHES:
        prefix = f"parp_data/{batch}/scoring_targets/"
        for name in [prefix + "test_targets.csv", prefix + "unblinding_audit.json", prefix + "prediction_gate.json"]:
            require(name in hashes, "Required target provenance missing from offline manifest: " + name)
        audit = json.loads((root / (prefix + "unblinding_audit.json")).read_text())
        archived_gate = json.loads((root / (prefix + "prediction_gate.json")).read_text())
        require(audit["status"] == "PASS" and str(audit["batch"]) == batch and
                audit["prediction_seal_sha256"] == manifest["original_prediction_seal_sha256"],
                "Released targets are not associated with this original prediction seal")
        require(audit["code_sha256"] == original_hashes["parp_data/extract_test_targets.py"],
                "Unblinding source differs from original sealed source")
        require(audit["targets_sha256"]["test_targets.csv"] == hashes[prefix + "test_targets.csv"],
                "Released target bytes differ from original unblinding audit")
        require(archived_gate["status"] == "PASS" and
                archived_gate["protocol_sha256"] == seal["protocol_sha256"] and
                archived_gate["prediction_seal_sha256"] == manifest["original_prediction_seal_sha256"] and
                archived_gate["frozen_artifact_sha256"] == original_hashes,
                "Archived original gate is inconsistent; offline mode does not recreate it")
        # All released-byte hashes were checked before these target metadata are read.
        metadata = pd.read_csv(root / (prefix + "test_targets.csv"),
                               usecols=["row_id", *IDENTITY_COLUMNS]).sort_values("row_id")
        require(metadata.row_id.is_unique and set(metadata.group) <= set(GROUPS),
                "Released target identity scope is invalid")
        require(len(metadata) == audit["heldout_pairs"] and
                metadata.group.value_counts().to_dict() == audit["test_groups"],
                "Released target metadata differ from unblinding audit")
        features[batch] = metadata
        expected = metadata.set_index("row_id")
        for inp, target in DIRECTIONS:
            name = f"{batch}_D{inp}_Y{target}"
            frame = predictions[predictions.batch.eq(batch) & predictions.input_rep.eq(inp) &
                                predictions.target_rep.eq(target)]
            require(set(frame.model) == set(MODELS), "Incomplete released model coverage: " + name)
            for model, part in frame.groupby("model"):
                require(part.row_id.is_unique and set(part.row_id) == set(expected.index),
                        "Incomplete released pair coverage: " + name + "/" + model)
                aligned = expected.loc[part.row_id]
                for column in IDENTITY_COLUMNS:
                    require(np.array_equal(part[column].to_numpy(), aligned[column].to_numpy()),
                            "Released prediction/target metadata mismatch: " + name + "/" + column)
            original_job = archived_gate["jobs"][name]
            require(original_job["pairs_per_model"] == len(expected) and
                    original_job["total_predictions"] == len(frame) and
                    set(original_job["models"]) == set(MODELS), "Original archived coverage differs: " + name)
            job_coverage[name] = original_job
    gate_reference = {
        "status": "OFFLINE_RELEASE_INTEGRITY_PASS_NOT_A_NEW_GATE",
        "prediction_seal_sha256": manifest["original_prediction_seal_sha256"],
        "protocol_sha256": seal["protocol_sha256"],
        "frozen_artifact_sha256": original_hashes, "jobs": job_coverage,
        "original_gate_reexecuted": False,
    }
    if manifest_path.is_relative_to(root):
        hashes[manifest_path.relative_to(root).as_posix()] = sha(manifest_path)
    return gate_reference, spec, predictions, features, hashes, prediction_files


def load_target_tables(root, features):
    """Called only after every preflight check for both batches has passed."""
    result = {}
    required = {"row_id", *IDENTITY_COLUMNS, "rep1_target", "rep2_target"}
    for batch in BATCHES:
        path = root / "parp_data" / batch / "scoring_targets/test_targets.csv"
        targets = pd.read_csv(path, float_precision="round_trip")
        require(required <= set(targets.columns), "Test target schema incomplete")
        require(targets.row_id.is_unique, "Duplicate test target row")
        expected = features[batch].set_index("row_id")
        require(set(targets.row_id) == set(expected.index), "Test target cohort differs from frozen eligible cohort")
        aligned = targets.set_index("row_id").loc[expected.index]
        for column in IDENTITY_COLUMNS:
            require(np.array_equal(aligned[column].to_numpy(), expected[column].to_numpy()),
                    "Target identity differs from features: " + column)
        require(np.isfinite(aligned[["rep1_target", "rep2_target"]].to_numpy(float)).all(),
                "Nonfinite test target: refuse target-based exclusions")
        result[batch] = aligned
    return result


def score(root, seal_path, out, threads, offline_manifest=None):
    start = time.monotonic()
    require(not out.exists() or not any(out.iterdir()), "Use a new empty scoring-output directory")
    require(seal_path.is_relative_to(root), "Prediction seal must be within the experiment directory")
    if offline_manifest is None:
        gate, spec, predictions, features, hashes, prediction_files = preflight(root, seal_path)
    else:
        gate, spec, predictions, features, hashes, prediction_files = offline_preflight(root, seal_path, offline_manifest)
    targets = load_target_tables(root, features)
    matched = set(spec["matched_ATR78"]["hgnc_ids"])
    directional, averaged, contrasts, bootstrap, coverage = [], [], [], [], []
    with threadpool_limits(limits=threads):
        for batch in BATCHES:
            f = features[batch].reset_index(drop=True)
            p = predictions[predictions.batch.eq(batch)]
            prediction_cube = np.empty((2, len(f), len(MODELS)), dtype=float)
            target_matrix = np.empty((2, len(f)), dtype=float)
            for d, (inp, target) in enumerate(DIRECTIONS):
                frame = p[p.input_rep.eq(inp) & p.target_rep.eq(target)]
                matrix = frame.pivot(index="row_id", columns="model", values="prediction")
                prediction_cube[d] = matrix.reindex(index=f.row_id, columns=MODELS).to_numpy(float)
                target_matrix[d] = targets[batch].loc[f.row_id, f"rep{target}_target"].to_numpy(float)
            require(np.isfinite(prediction_cube).all(), "Incomplete prediction cube")
            for cohort in COHORTS:
                cohort_mask = np.ones(len(f), dtype=bool)
                if cohort == "matched_ATR78_secondary":
                    cohort_mask = (f.hgnc_a.isin(matched) & f.hgnc_b.isin(matched)).to_numpy()
                for group in GROUPS:
                    indices = np.flatnonzero(cohort_mask & f.group.eq(group).to_numpy())
                    meta = f.iloc[indices]
                    expected = spec["expected_input_only_coverage"][batch][cohort][group]
                    observed_nodes = len(set(meta.hgnc_a) | set(meta.hgnc_b))
                    require(len(meta) == expected["n_pairs"] and observed_nodes == expected["n_gene_nodes"],
                            "Prespecified group/cohort coverage changed")
                    parts = summarize_subset(meta, prediction_cube[:, indices], target_matrix[:, indices],
                                             batch, group, cohort)
                    directional.extend(parts[0]); averaged.extend(parts[1]); contrasts.extend(parts[2])
                    bootstrap.append(parts[3])
                    coverage.append({"batch": batch, "group": group, "cohort": cohort,
                                     "n_pairs": len(meta), "n_gene_nodes": observed_nodes,
                                     "frozen_candidate_genes": 374 if cohort == "full_RNA100" else 78,
                                     "target_based_exclusions": 0})
    # Detect any input mutation while scoring before writing completion artifacts.
    for name, expected in hashes.items():
        require(sha(root / name) == expected, "Scoring input changed during execution: " + name)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(directional).to_csv(out / "metrics_by_direction.csv", index=False, na_rep="NA")
    pd.DataFrame(averaged).to_csv(out / "metrics_mean_directions.csv", index=False, na_rep="NA")
    pd.DataFrame(contrasts).to_csv(out / "paired_bootstrap_contrasts.csv", index=False, na_rep="NA")
    pd.DataFrame(coverage).to_csv(out / "cohort_coverage.csv", index=False)
    write_json(out / "bootstrap_diagnostics.json", bootstrap)
    write_json(out / "scoring_input_manifest.json", {
        "protocol_sha256": gate["protocol_sha256"],
        "prediction_seal_sha256": gate["prediction_seal_sha256"],
        "prediction_files_from_seal": prediction_files, "files_sha256": hashes,
    })
    if offline_manifest is None:
        # Small, explicit release contract. Raw counts, RNA and feature tables are
        # intentionally unnecessary for this post-release rescore mode.
        essential = ["code/score_frozen.py", "code/scoring_spec.json", "code/scoring_self_test.json",
                     "parp_data/extract_test_targets.py", seal_path.relative_to(root).as_posix(),
                     *prediction_files]
        for batch in BATCHES:
            essential.extend(f"parp_data/{batch}/scoring_targets/{name}"
                             for name in ["test_targets.csv", "unblinding_audit.json", "prediction_gate.json"])
        write_json(out / "offline_rescore_manifest.json", {
            "status": "released_frozen_scoring_inputs_not_a_new_gate",
            "created_at_utc": timestamp(), "score_code_sha256": sha(__file__),
            "original_prediction_seal_sha256": gate["prediction_seal_sha256"],
            "protocol_sha256": gate["protocol_sha256"],
            "prediction_files_from_seal": prediction_files,
            "files_sha256": {name: hashes[name] for name in essential},
            "scope": "Verify and rescore released frozen predictions and previously decoded targets. Does not reexecute the original gate or refit models.",
        })
    summary = {
        "status": "PASS", "completed_at_utc": timestamp(),
        "run_mode": "full_gate_scoring" if offline_manifest is None else "offline_release_rescoring",
        "original_gate_reexecuted": offline_manifest is None,
        "elapsed_seconds": time.monotonic() - start,
        "score_code_sha256": sha(__file__), "scoring_spec_sha256": sha(root / "code/scoring_spec.json"),
        "protocol_sha256": gate["protocol_sha256"], "prediction_seal_sha256": gate["prediction_seal_sha256"],
        "models": MODELS, "batches": BATCHES, "directions": DIRECTIONS,
        "groups": GROUPS, "cohorts": COHORTS, "target_based_exclusions": 0,
        "directional_metric_rows": len(directional), "mean_direction_metric_rows": len(averaged),
        "prespecified_contrast_rows": len(contrasts), "bootstrap_draws_per_nonempty_subset": DRAW_COUNT,
        "bootstrap_seed": BOOTSTRAP_SEED, "conditional_scope": CONDITIONAL_SCOPE,
        "primary_analysis": "2023/full_RNA100/primary_pair_test; direction-specific and within-pair mean MSE",
        "matched_subset_role": "Prespecified secondary reporting only; no retraining or replacement of full cohort",
        "comparators": "All other 13 frozen model names, including development-selected best_external; no test selection",
        "correlations": "Direction-specific only; average ranks for Spearman ties; undefined values are NA with reasons",
        "relative_improvement": "100*(comparator_MSE-PaD_MSE)/comparator_MSE; positive favors PaD",
        "zero_relative_denominator": "Relative estimate/CI NA as applicable; no undefined draws silently dropped",
        "multiple_comparison_adjustment": "None; all intervals are unadjusted prespecified 95% percentile intervals",
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scipy": scipy.__version__},
        "outputs_sha256": {p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file()},
    }
    write_json(out / "scoring_completion.json", summary)
    print(json.dumps({"status": "PASS", "output": str(out),
                      "directional_metric_rows": len(directional),
                      "mean_direction_metric_rows": len(averaged),
                      "contrast_rows": len(contrasts)}, indent=2))


def self_test(out):
    """Meaningful hand-checks using no experiment, prediction, or target files."""
    checks = []
    # A triangle with hand-worked node counts: means 8/3, 1; third draw empty.
    v = np.array([[1.0], [2.0], [5.0]])
    a, b = np.array([0, 1, 0]), np.array([1, 2, 2])
    nodes = np.array([[1, 1, 1], [2, 1, 0], [3, 0, 0]])
    means, valid, totals = weighted_node_block(v, a, b, nodes)
    require(np.allclose(means[:, 0], [8 / 3, 1]) and valid.tolist() == [True, True, False]
            and totals.tolist() == [3, 2, 0], "Hand-calculated node weighting failed")
    checks.append("manual_triangle_multiplicity_products_and_zero_weight_detection")
    genes_a, genes_b = ["A", "B", "A"], ["B", "C", "C"]
    base = np.array([1.0, 4.0, 9.0])
    values = np.column_stack([base, base * 0.5, base * 3, base * 1.5])
    one, info = node_bootstrap_means(values, genes_a, genes_b)
    two, replay = node_bootstrap_means(values, genes_a, genes_b)
    require(np.array_equal(one, two) and info == replay, "Seed replay differs")
    require(np.allclose(relative_mse_improvement(one[:, 1], one[:, 0]), 50) and
            np.allclose(relative_mse_improvement(one[:, 3], one[:, 2]), 50),
            "All loss columns must share paired node weights")
    checks.extend(["2000_draw_fixed_seed_exact_replay", "shared_weights_preserve_proportional_gain_across_directions"])
    tiny, small = node_bootstrap_means(np.array([[2.0, 1.0]]), ["A"], ["B"], draws=31)
    require(np.array_equal(tiny, np.tile([2.0, 1.0], (31, 1))) and
            small["zero_total_weight_draws_discarded"] > 0 and
            small["attempted_draws"] == 31 + small["zero_total_weight_draws_discarded"],
            "Zero-weight rejection/regeneration accounting failed")
    checks.append("two_node_empty_draws_regenerated_and_explicitly_counted")
    require(np.allclose(relative_mse_improvement(np.array([1.0, 4.0]), np.array([2.0, 2.0])), [50, -100]),
            "Improvement sign or percentage scale is wrong")
    require(np.isnan(relative_mse_improvement(np.array([1.0]), np.array([0.0]))[0]),
            "Zero comparator loss must give undefined relative gain")
    checks.append("improvement_sign_percent_scale_and_zero_denominator_NA")
    perfect = correlations([1, 2, 2, 4], [5, 7, 7, 11])
    require(abs(perfect["pearson"] - 1) < 1e-14 and abs(perfect["spearman"] - 1) < 1e-14,
            "Tie-aware monotone correlation failed")
    require(correlations([1, 2, 3], [3, 2, 1])["pearson"] == -1, "Negative Pearson failed")
    for x, y, reason in [([1], [2], "fewer_than_two"), ([1, 1], [2, 3], "constant_target"),
                         ([1, 2], [3, 3], "constant_prediction"),
                         ([1, np.nan], [2, 3], "nonfinite_input")]:
        result = correlations(x, y)
        require(result["pearson"] is None and result["spearman"] is None and
                reason in result["pearson_status"], "Undefined correlation needs explicit NA")
    checks.append("Pearson_Spearman_ties_sign_constants_missingness_and_small_sample_NA")
    # Opposite signed errors must not cancel by averaging predictions first.
    meta = pd.DataFrame({"hgnc_a": genes_a, "hgnc_b": genes_b})
    observations = np.zeros((2, 3))
    prediction = np.zeros((2, 3, len(MODELS)))
    prediction[0] = 1.0
    prediction[1] = -3.0
    prediction[:, :, MODELS.index("strong_additive")] *= 2
    directional, average, contrasts, diagnostics = summarize_subset(
        meta, prediction, observations, "synthetic", "synthetic", "synthetic")
    pad = next(row for row in average if row["model"] == "PaD")
    require(pad["mse"] == 5 and pad["mae"] == 2 and pad["n_pairs"] == 3,
            "Directions must average per-pair losses, not predictions")
    comparison = [r for r in contrasts if r["comparator"] == "strong_additive"]
    require(len(comparison) == 3 and all(r["relative_mse_improvement_pct"] == 75 and
            r["relative_ci95_low_pct"] == 75 and r["relative_ci95_high_pct"] == 75 for r in comparison),
            "Directional and within-pair-average contrast CIs must use shared weights")
    require(diagnostics["n_gene_nodes"] == 3 and diagnostics["n_pairs"] == 3,
            "Nodes must come only from actual endpoints")
    checks.extend(["two_direction_squared_loss_before_pair_average_no_error_cancellation",
                   "all_14_models_13_comparators_and_three_direction_summaries",
                   "directional_and_mean_loss_percentile_CIs_preserve_pairing"])
    empty = summarize_subset(meta.iloc[:0], prediction[:, :0], observations[:, :0],
                             "synthetic", "synthetic", "synthetic")
    require(empty[0][0]["mse"] is None and empty[3]["status"] == "NA_empty_prespecified_subset",
            "Empty prespecified cohorts must report NA")
    checks.append("empty_prespecified_subset_NA_without_fabricated_bootstrap")
    report = {"status": "PASS", "created_at_utc": timestamp(), "score_code_sha256": sha(__file__),
              "real_targets_opened": False, "real_predictions_opened": False,
              "experiment_inputs_opened": False, "checks": checks,
              "synthetic_triangle_zero_weight_draws": info["zero_total_weight_draws_discarded"],
              "synthetic_single_edge_zero_weight_draws": small["zero_total_weight_draws_discarded"],
              "versions": {"python": platform.python_version(), "numpy": np.__version__,
                           "pandas": pd.__version__, "scipy": scipy.__version__}}
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, report)
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--self-test", action="store_true")
    modes.add_argument("--score", action="store_true")
    modes.add_argument("--offline-rescore", action="store_true")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--prediction-seal", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--self-test-output", type=Path)
    parser.add_argument("--offline-manifest", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    require(args.threads >= 1, "threads must be positive")
    root = args.root.resolve()
    if args.self_test:
        out = (args.self_test_output or root / "code/scoring_self_test.json").resolve()
        with threadpool_limits(limits=args.threads):
            self_test(out)
        return
    out = (args.output or root / "results/frozen_scores").resolve()
    seal_path = (args.prediction_seal or root / "predictions_frozen.json").resolve()
    offline = (args.offline_manifest or root / "offline_rescore_manifest.json").resolve() if args.offline_rescore else None
    score(root, seal_path, out, args.threads, offline_manifest=offline)


if __name__ == "__main__":
    main()
