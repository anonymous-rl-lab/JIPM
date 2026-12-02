#!/usr/bin/env python3
"""Amendment 01: identical-objective convergence follow-up; NG-MC reused unchanged.

This runner never opens raw counts or held-out target files. The sole supervised
input is development_targets.csv, whose rows are checked against frozen groups.
"""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import hashlib
import importlib.util
import itertools
import json
import sys
import time
import traceback
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist

from external_models import fit_emf, fit_ngmc, FrozenMatrixCompletion
from external_convergence import fit_emf_converged

SEALED_PROTOCOL = "33410b29e2e5734a9c628279ff56eddb352bba81f50d061819ac16f9fc743a05"
EXPECTED_CORE = "e73a979dc1b976fc63ee1aa6d85ef0ea941b70ecdbae2bd1dc1afbccaea59422"
FORMS = ("raw_endpoint", "natural_transport_residual")
FAMILIES = ("EMF_b", "KEMF_b", "NGMC")
IDENTITY = ["row_id", "pair_id", "hgnc_a", "hgnc_b", "group"]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8*1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def code_hashes(root):
    paths = [root/"run_external.py", root/"run_external_converged.py", root/"code/atr_core.py"]
    paths.extend(sorted((root/"external_convergence").glob("*.py")))
    paths.extend(sorted((root/"external_models").glob("*.py")))
    return {str(p.relative_to(root)): sha(p) for p in paths}


def load_core(root):
    path = root/"code/atr_core.py"
    if sha(path) != EXPECTED_CORE:
        raise ValueError("The scientific FeatureBank source differs from the frozen ATR core.")
    spec = importlib.util.spec_from_file_location("sealed_atr_core", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_inputs(root, year, rep, protocol):
    data = root/"parp_data"/str(year)/"data"
    audit = json.loads((data/"access_audit.json").read_text())
    if audit["protocol_sha256"] != SEALED_PROTOCOL or audit["heldout_drug_double_numeric_fields_parsed"] != 0:
        raise ValueError("Input extraction is not a clean sealed train/development extraction.")
    names = ("eligible_features.csv", "development_targets.csv", "gene_expression.npz", "gene_quality.csv")
    hashes = {name: sha(data/name) for name in names}
    for name, digest in hashes.items():
        if digest != audit["output_sha256"][name]:
            raise ValueError("Extracted input hash changed: " + name)
    rows = pd.read_csv(data/"eligible_features.csv").sort_values("row_id").reset_index(drop=True)
    targets = pd.read_csv(data/"development_targets.csv")
    if not rows.row_id.is_unique or not rows.pair_id.is_unique or not targets.row_id.is_unique:
        raise ValueError("Pair identifiers must be unique.")
    allowed = {"train", "development"}
    if not set(targets.group) <= allowed:
        raise ValueError("A held-out group appears in the supervised input file.")
    fitting_ids = set(rows.loc[rows.group.isin(allowed), "row_id"])
    if set(targets.row_id) != fitting_ids:
        raise ValueError("Supervised input rows differ from train/development membership.")
    for field in IDENTITY[1:]:
        left = rows.set_index("row_id").loc[targets.row_id, field].to_numpy()
        if not np.array_equal(left, targets[field].to_numpy()):
            raise ValueError("Target-feature identity mismatch: " + field)
    frozen = pd.read_csv(root/"protocol/initial_pair_split.csv").set_index("row_id")
    for field in IDENTITY[1:]:
        if not np.array_equal(frozen.loc[rows.row_id, field].to_numpy(), rows[field].to_numpy()):
            raise ValueError("Pair membership changed after the split was frozen.")
    target_rep = 3-rep
    y = rows.row_id.map(targets.set_index("row_id")[f"rep{target_rep}_target"]).to_numpy(float)
    tr = np.flatnonzero(rows.group.eq("train").to_numpy())
    dev = np.flatnonzero(rows.group.eq("development").to_numpy())
    outer = np.flatnonzero(~rows.group.isin(allowed).to_numpy())
    if not len(tr) or not len(dev) or not len(outer):
        raise ValueError("A required train/development/evaluation partition is empty.")
    if not np.isfinite(y[np.r_[tr, dev]]).all() or not np.isnan(y[outer]).all():
        raise ValueError("Observed training labels or mandatory held-out NaN mask failed.")
    offset = (rows[f"rep{rep}_ut_ab"] + rows[f"rep{rep}_drug_a"] - rows[f"rep{rep}_ut_a"]
              + rows[f"rep{rep}_drug_b"] - rows[f"rep{rep}_ut_b"]).to_numpy(float)
    if not np.isfinite(offset).all():
        raise ValueError("The legal natural transport offset is non-finite.")
    hashes["access_audit.json"] = sha(data/"access_audit.json")
    return data, rows, y, offset, tr, dev, outer, hashes


def rbf(representation, training_genes):
    distance = pdist(representation[training_genes], "sqeuclidean")
    median = max(float(np.median(distance)), 1e-8)
    result = np.exp(-cdist(representation, representation, "sqeuclidean") / median)
    return result, median


def preprocessing(core, data, rows, fit, rep, out, stage, seed):
    start = time.perf_counter()
    bank = core.FeatureBank(data, rows, fit, rep, seed=seed, max_landmarks=1)
    used = set(rows.hgnc_a) | set(rows.hgnc_b)
    active = np.array([i for i, gid in enumerate(bank.gids) if gid in used], dtype=int)
    gids = bank.gids[active]
    lookup = {gid: i for i, gid in enumerate(gids)}
    ia = rows.hgnc_a.map(lookup).to_numpy(int)
    ib = rows.hgnc_b.map(lookup).to_numpy(int)
    tg = np.unique(np.r_[ia[fit], ib[fit]])
    if not np.array_equal(active[tg], bank.training_genes):
        raise ValueError("External and common-core preprocessing training genes disagree.")
    pc = bank.pc[active, :64]
    energy = max(float(np.sqrt(np.mean(np.sum(pc[tg]**2, axis=1))/64)), 1e-8)
    rna = np.c_[pc/energy, bank.q[active]]
    pieces = []
    for side in ("a", "b"):
        piece = rows[[f"hgnc_{side}", f"rep{rep}_ut_{side}", f"rep{rep}_drug_{side}"]].copy()
        piece.columns = ["gene", "ut", "drug"]
        pieces.append(piece)
    per_gene = pd.concat(pieces, ignore_index=True).groupby("gene")
    if float((per_gene[["ut", "drug"]].max()-per_gene[["ut", "drug"]].min()).to_numpy().max()) > 1e-12:
        raise ValueError("Single-functional values are inconsistent across pairs for one gene.")
    functional_raw = per_gene[["ut", "drug"]].first().reindex(gids).to_numpy(float)
    mu, sd = functional_raw[tg].mean(axis=0), functional_raw[tg].std(axis=0)
    sd = np.where(sd > 1e-8, sd, 1.)
    functional = (functional_raw-mu)/sd
    if not np.isfinite(rna).all() or not np.isfinite(functional).all():
        raise ValueError("Non-finite side-information features.")
    combined = np.c_[rna, functional]
    kernel, median_combined = rbf(combined, tg)
    kernel += 1e-6*np.eye(len(gids))
    rna_net, median_rna = rbf(rna, tg)
    d_net, median_functional = rbf(functional, tg)
    np.fill_diagonal(rna_net, 0.)
    np.fill_diagonal(d_net, 0.)
    networks = np.stack([rna_net, d_net])
    directory = out/"preprocessing"
    directory.mkdir(exist_ok=True)
    np.savez_compressed(directory/f"{stage}.npz", gene_ids=gids, training_gene_indices=tg,
                        rna_covariates=rna, functional_covariates=functional, pc_energy=energy,
                        functional_mean=mu, functional_std=sd,
                        median_combined=median_combined, median_rna=median_rna,
                        median_functional=median_functional)
    metadata = dict(stage=stage, n_genes=len(gids), n_training_genes=len(tg),
                    n_fit_pairs=len(fit), source_rep=rep, seed=seed, pc_components=64,
                    pc_energy=energy, functional_mean=mu.tolist(), functional_std=sd.tolist(),
                    median_combined=median_combined, median_rna=median_rna,
                    median_functional=median_functional, kernel_jitter=1e-6,
                    network_normalization="row inside adapter", network_count=2,
                    network_diagonal=0, common_core_audit=bank.audit,
                    fit_row_id_sha256=hashlib.sha256(rows.iloc[fit].row_id.to_numpy(dtype="<i8").tobytes()).hexdigest(),
                    runtime_seconds=time.perf_counter()-start,
                    npz_sha256=sha(directory/f"{stage}.npz"))
    dump(directory/f"{stage}.json", metadata)
    return dict(gids=gids, ia=ia, ib=ib, kernel=kernel, networks=networks, metadata=metadata)


def matrix(labels, fit, prep):
    n = len(prep["gids"])
    result = np.full((n, n), np.nan)
    a, b = prep["ia"][fit], prep["ib"][fit]
    if np.any(a == b) or not np.isfinite(labels[fit]).all():
        raise ValueError("Invalid diagonal pair or fitting target.")
    result[a, b] = labels[fit]
    result[b, a] = labels[fit]
    if np.isfinite(result).sum() != 2*len(fit):
        raise ValueError("Training matrix duplicated or lost an unordered pair.")
    return result


def configs(family, n, protocol):
    source = protocol["published_external_models"]
    if family == "NGMC":
        p = source["NGMC"]
        ranks = sorted({min(int(k), n-1) for k in p["rank"]})
        return [dict(family=family, rank=r, lambda_reg=l, lambda_p=lp,
                     alpha=p["alpha"], alpha_p=p["alpha_p"])
                for r, l, lp in itertools.product(ranks, p["lambda_u_v"], p["lambda_p"])]
    p = source["EMF"]
    ranks = sorted({min(int(k), n-1) for k in p["rank"]})
    return [dict(family=family, rank=r, lambda_reg=l)
            for r, l in itertools.product(ranks, p["effective_lambda"])]


def fitted(x, config, prep, protocol, final=False):
    family = config["family"]
    seed = protocol["selection"]["seeds"]["main"]
    if family == "NGMC":
        raise RuntimeError("Amendment 01 reuses NG-MC outputs; no new NG-MC fit is permitted here.")
    p = protocol["published_external_models"]["EMF"]
    return fit_emf_converged(x, rank=config["rank"], lambda_reg=config["lambda_reg"],
                   kernel=prep["kernel"] if family == "KEMF_b" else None, seed=seed,
                   baseline_maxiter=p["maxiter_refit" if final else "maxiter_selection"],
                   maxiter=5000,ftol=1e-13,gtol=1e-7)


def numerical_quality(model, family):
    d = model.diagnostics
    finite = bool(np.isfinite(model.imputed).all())
    if family == "NGMC":
        improved = (d["final_training_frobenius"] is not None and
                    d["final_training_frobenius"] <= d["initial_training_frobenius"]*(1+1e-10))
        enough = d["iterations"] >= 25
        return dict(usable=bool(finite and improved and enough), finite=finite,
                    improved_training_objective=bool(improved), at_least_25_iterations=bool(enough),
                    converged=False, status="upstream_training_error_increase" if d["stopped_on_training_increase"] else "fixed_iteration_budget",
                    note="NG-MC has no stationary-gradient convergence test; finite output is not convergence")
    improved = d["final_objective"] <= d["initial_objective"] + 1e-10*max(1., abs(d["initial_objective"]))
    criterion = bool(d["success"] and (d["whitened_gradient_inf_norm"]<=1e-7 or d["last_objective_relative_delta"]<=1.01e-13))
    return dict(usable=bool(finite and improved and criterion), finite=finite,
                improved_training_objective=bool(improved), converged=bool(d["success"]),
                gradient_tolerance_satisfied=bool(d["whitened_gradient_inf_norm"] <= 1e-7),
                stricter_numerical_criterion_satisfied=criterion,
                status=d["message"], note="Success may be ftol=1e-13 in whitened coordinates; both gradient coordinate systems retained")


def long_prediction(rows, indices, prediction, name, rep, year):
    frame = rows.iloc[indices][IDENTITY].copy()
    frame["model"] = name
    frame["prediction"] = np.asarray(prediction)[indices]
    frame["input_rep"], frame["target_rep"], frame["batch"] = rep, 3-rep, str(year)
    return frame


def run_job(root_string, year, rep, resume, amendment_sha256):
    root = Path(root_string)
    started = now()
    protocol_path = root/"protocol/experiment_protocol.json"
    if sha(protocol_path) != SEALED_PROTOCOL:
        raise ValueError("Locked protocol hash does not match.")
    protocol = json.loads(protocol_path.read_text())
    data, rows, y, offset, tr, dev, outer, input_hashes = load_inputs(root, year, rep, protocol)
    original_out = root/"results"/f"external_{year}_D{rep}_Y{3-rep}"
    original_completion = json.loads((original_out/"completion.json").read_text())
    if not original_completion["complete"]:
        raise ValueError("Original history must complete before convergence follow-up.")
    for relative, expected in original_completion["outputs_sha256"].items():
        if sha(original_out/relative) != expected:
            raise ValueError("Original numerical-history output changed: " + relative)
    original_manifest = json.loads((original_out/"run_manifest.json").read_text())
    if original_manifest["input_sha256"] != input_hashes:
        raise ValueError("Inputs changed between original and convergence runs.")
    amendment_path = root/"protocol/optimization_amendment_01.json"
    if sha(amendment_path) != amendment_sha256:
        raise ValueError("Numerical amendment hash mismatch.")
    amendment = json.loads(amendment_path.read_text())
    if amendment["implementation_sha256"] != code_hashes(root):
        raise ValueError("Code differs from the sealed numerical-amendment implementation.")
    original_completion_key = str((original_out/"completion.json").relative_to(root))
    if amendment["original_run_completion_sha256"][original_completion_key] != sha(original_out/"completion.json"):
        raise ValueError("Original completion record differs from the amendment snapshot.")
    out = root/"results"/f"external_converged_{year}_D{rep}_Y{3-rep}"
    out.mkdir(parents=True, exist_ok=True)
    manifest = dict(protocol_sha256=SEALED_PROTOCOL, amendment_sha256=amendment_sha256,
                    original_completion_sha256=sha(original_out/"completion.json"), code_sha256=code_hashes(root), input_sha256=input_hashes,
                    year=str(year), input_rep=rep, target_rep=3-rep, seed=protocol["selection"]["seeds"]["main"],
                    train_pairs=len(tr), development_pairs=len(dev), outer_pairs=len(outer),
                    group_counts={str(k): int(v) for k,v in rows.group.value_counts().items()},
                    target_supervision="target repeat; train/development only; outer target array forced/verified NaN",
                    allowed_source_columns=[f"rep{rep}_{v}" for v in ["ut_a", "ut_b", "drug_a", "drug_b", "ut_ab"]],
                    representation="RNA PC64 training-gene energy normalization plus four standardized quality coordinates; functional two singles standardized over unique training genes",
                    RBF="exp(-squared_distance / median training-gene pair squared_distance); KEMF +1e-6 diagonal; two NGMC networks diagonal zero and row normalized",
                    selection_tie_rule="minimum exact development MSE, then canonical configuration JSON",
                    numerical_eligibility="EMF finite, not worse than same-mask warmstart, solver success and whitened gtol1e-7 or relative last-delta<=1.01e-13; NGMC unchanged original result",
                    no_heldout_target_files_opened=True, no_heldout_scores_computed=True)
    manifest_path = out/"run_manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous != manifest:
            raise ValueError("Existing run manifest differs; do not overwrite a frozen run.")
        if not resume:
            raise ValueError("Existing run requires --resume.")
        completion = out/"completion.json"
        if completion.exists():
            done = json.loads(completion.read_text())
            if done.get("complete"):
                for name, digest in done["outputs_sha256"].items():
                    if sha(out/name) != digest:
                        raise ValueError("Completed output changed: " + name)
                print(f"SKIP COMPLETE {out.name}", flush=True)
                return done
    else:
        dump(manifest_path, manifest)
    print(f"START {out.name}: train={len(tr)} dev={len(dev)} outer={len(outer)}", flush=True)
    core = load_core(root)
    inner = preprocessing(core, data, rows, tr, rep, out, "inner_train", manifest["seed"])
    targets = {"raw_endpoint": y, "natural_transport_residual": y-offset}
    matrices = {form: matrix(labels, tr, inner) for form, labels in targets.items()}
    results, winners, development_frames = [], {}, []
    cache = out/"selection_cache"
    cache.mkdir(exist_ok=True)
    for family, form in itertools.product(FAMILIES, FORMS):
        name = family+"_"+form
        if family == "NGMC":
            source_cache = original_out/"selection_cache"/(name+".npz")
            if not source_cache.exists():
                raise ValueError("Original NG-MC development-prediction cache is missing.")
            shutil.copyfile(source_cache,cache/(name+".npz"))
        candidates = []
        for number, config in enumerate(configs(family, len(inner["gids"]), protocol)):
            record_path = out/"trial_diagnostics"/name/f"{number:03d}.json"
            record = None
            if family == "NGMC":
                original_trial = original_out/"trial_diagnostics"/name/f"{number:03d}.json"
                record = json.loads(original_trial.read_text())
                if record["config"] != config or record["form"] != form:
                    raise ValueError("Original NG-MC candidate order differs.")
                record["reused_unchanged_from"] = str(original_trial.relative_to(root))
                record["original_trial_sha256"] = sha(original_trial)
                dump(record_path,record)
            if resume and record_path.exists():
                record = json.loads(record_path.read_text())
                if record["config"] != config or record["form"] != form:
                    raise ValueError("Resumed candidate differs from the frozen order.")
            if record is None:
                record = dict(model=name, family=family, form=form, config=config, trial_index=number, started_utc=now())
                try:
                    model = fitted(matrices[form], config, inner, protocol)
                    pred = model.imputed[inner["ia"], inner["ib"]]
                    if form != "raw_endpoint":
                        pred = pred+offset
                    dev_mse = float(np.mean((pred[dev]-y[dev])**2))
                    quality = numerical_quality(model, family)
                    if not np.isfinite(dev_mse):
                        quality["usable"] = False
                        dev_mse = None
                    record.update(development_mse=dev_mse, quality=quality, diagnostics=dict(model.diagnostics), error=None)
                    if quality["usable"]:
                        earlier = [r for r in candidates if r["quality"]["usable"]]
                        if not earlier or (dev_mse, canonical(config)) < min((r["development_mse"], canonical(r["config"])) for r in earlier):
                            np.savez_compressed(cache/(name+".npz"), prediction=pred[dev], config=np.asarray(canonical(config)))
                except Exception as exc:
                    record.update(development_mse=None, quality=dict(usable=False, converged=False),
                                  diagnostics=None, error=type(exc).__name__+": "+str(exc), traceback=traceback.format_exc())
                record["finished_utc"] = now()
                dump(record_path, record)
            candidates.append(record)
            results.append(record)
            flat = []
            for r in results:
                d = r.get("diagnostics") or {}
                flat.append(dict(model=r["model"], trial_index=r["trial_index"], **r["config"],
                                 development_mse=r["development_mse"], usable=r["quality"]["usable"],
                                 converged=r["quality"].get("converged", False), iterations=d.get("iterations"),
                                 runtime_seconds=d.get("runtime_seconds"),
                                 gradient_inf_norm=d.get("gradient_inf_norm"),
                                 optimizer_status=r["quality"].get("status"), error=r.get("error")))
            pd.DataFrame(flat).to_csv(out/"trials.csv", index=False)
            print(f"TRIAL {out.name} {name} {number+1}/{len(configs(family,len(inner['gids']),protocol))} usable={record['quality']['usable']} dev_mse={record['development_mse']}", flush=True)
        viable = [r for r in candidates if r["quality"]["usable"]]
        if not viable:
            print(f"NO USABLE CANDIDATE {out.name} {name}", flush=True)
            continue
        selected = min(viable, key=lambda r: (r["development_mse"], canonical(r["config"])))
        winners[name] = selected
        cached = cache/(name+".npz")
        need_replay = not cached.exists()
        if not need_replay:
            with np.load(cached, allow_pickle=False) as z:
                need_replay = str(z["config"]) != canonical(selected["config"])
                if not need_replay:
                    dev_prediction = z["prediction"].copy()
        if need_replay:
            replay_model = fitted(matrices[form], selected["config"], inner, protocol)
            replay_pred = replay_model.imputed[inner["ia"], inner["ib"]]
            if form != "raw_endpoint":
                replay_pred += offset
            dev_prediction = replay_pred[dev]
        replay_mse = float(np.mean((dev_prediction-y[dev])**2))
        if not np.isclose(replay_mse, selected["development_mse"], rtol=1e-12, atol=1e-12):
            raise ValueError("Selected candidate's development predictions do not replay.")
        full_pred = np.full(len(rows), np.nan)
        full_pred[dev] = dev_prediction
        development_frames.append(long_prediction(rows, dev, full_pred, name, rep, year))
    best = min(winners, key=lambda k:(winners[k]["development_mse"], k)) if winners else None
    selection = dict(protocol_sha256=SEALED_PROTOCOL, run_manifest_sha256=sha(manifest_path),
                     amendment_sha256=amendment_sha256,
                     selected_utc=now(), winners=winners, best_external_model=best,
                     complete_family_form_search=len(results)==sum(len(configs(f,len(inner["gids"]),protocol))*len(FORMS) for f in FAMILIES),
                     expected_family_forms=[f+"_"+v for f,v in itertools.product(FAMILIES,FORMS)],
                     missing_family_forms=[f+"_"+v for f,v in itertools.product(FAMILIES,FORMS) if f+"_"+v not in winners],
                     selection_source="development MSE only; no outer labels loaded or scored")
    dump(out/"selected.json", selection)
    if development_frames:
        pd.concat(development_frames, ignore_index=True).to_csv(out/"development_predictions.csv",index=False)
    final_fit = np.sort(np.r_[tr, dev])
    final = preprocessing(core, data, rows, final_fit, rep, out, "train_plus_development", manifest["seed"])
    final_matrices = {form: matrix(labels, final_fit, final) for form, labels in targets.items()}
    prediction_frames, final_status = [], {}
    for name, selected in winners.items():
        config, form = selected["config"], selected["form"]
        try:
            if config["family"] == "NGMC":
                original_gene_ids = np.load(original_out/"preprocessing/train_plus_development.npz",allow_pickle=False)["gene_ids"]
                if not np.array_equal(original_gene_ids,final["gids"]):
                    raise ValueError("Gene ordering changed before NG-MC reuse.")
                model = FrozenMatrixCompletion.load(original_out/"models"/name)
            else:
                model = fitted(final_matrices[form], config, final, protocol, final=True)
            quality = numerical_quality(model, config["family"])
            if config["family"] == "NGMC":
                (out/"models").mkdir(exist_ok=True)
                for suffix in (".npz",".json"):
                    shutil.copyfile(original_out/"models"/(name+suffix),out/"models"/(name+suffix))
            else:
                model.save(out/"models"/name)
            pred = model.imputed[final["ia"], final["ib"]]
            if form != "raw_endpoint":
                pred = pred+offset
            if not np.isfinite(pred).all():
                raise FloatingPointError("Final model has non-finite pair predictions.")
            # Replay frozen coefficients, not reconstructed/truth-filled train entries.
            replay = FrozenMatrixCompletion.load(out/"models"/name).imputed
            if not np.array_equal(replay, model.imputed):
                raise ValueError("Frozen final model does not replay exactly.")
            final_status[name] = dict(quality=quality, diagnostics=dict(model.diagnostics),
                                      coefficient_replay_max_abs=0., error=None)
            prediction_frames.append(long_prediction(rows, outer, pred, name, rep, year))
            if name == best:
                prediction_frames.append(long_prediction(rows, outer, pred, "best_external", rep, year))
            print(f"FINAL {out.name} {name} usable={quality['usable']} iterations={model.diagnostics['iterations']}", flush=True)
        except Exception as exc:
            final_status[name] = dict(quality=dict(usable=False, converged=False), error=type(exc).__name__+": "+str(exc), traceback=traceback.format_exc())
            print(f"FINAL FAILURE {out.name} {name}: {exc}", flush=True)
    if prediction_frames:
        pd.concat(prediction_frames, ignore_index=True).to_csv(out/"predictions.csv",index=False)
    if code_hashes(root) != manifest["code_sha256"] or sha(protocol_path) != SEALED_PROTOCOL:
        raise ValueError("Code or protocol changed during the run.")
    if sha(amendment_path) != amendment_sha256:
        raise ValueError("Numerical amendment changed during the run.")
    expected_names = selection["expected_family_forms"]
    complete = (len(winners)==len(expected_names) and all(final_status.get(k,{}).get("quality",{}).get("usable",False) for k in expected_names))
    outputs = {str(p.relative_to(out)): sha(p) for p in sorted(out.rglob("*"))
               if p.is_file() and p.name not in {"completion.json"} and not p.name.endswith(".tmp")}
    done = dict(complete=bool(complete), status="COMPLETE_PREDICTIONS_WITH_EXPLICIT_OPTIMIZER_DIAGNOSTICS" if complete else "INCOMPLETE_OR_NUMERICALLY_UNUSABLE_BASELINE",
                started_utc=started, finished_utc=now(), protocol_sha256=SEALED_PROTOCOL,
                amendment_sha256=amendment_sha256,
                run_manifest_sha256=sha(manifest_path), best_external_model=best,
                n_trials=len(results), n_usable_trials=sum(r["quality"]["usable"] for r in results),
                n_solver_converged_trials=sum(r["quality"].get("converged",False) for r in results),
                final_models=final_status, outputs_sha256=outputs,
                no_heldout_target_files_opened=True, no_heldout_scores_computed=True)
    dump(out/"completion.json", done)
    print(f"DONE {out.name}: complete={complete}; trials={len(results)} usable={done['n_usable_trials']}", flush=True)
    return done


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--years", nargs="+", default=["2023", "2022"], choices=["2023", "2022"])
    parser.add_argument("--reps", nargs="+", type=int, default=[1,2], choices=[1,2])
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--amendment-sha256", required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    jobs = list(itertools.product(args.years, args.reps))
    failed = []
    with ProcessPoolExecutor(max_workers=min(max(args.jobs,1),len(jobs))) as pool:
        futures = {pool.submit(run_job,str(root),year,rep,args.resume,args.amendment_sha256):(year,rep) for year,rep in jobs}
        for future in as_completed(futures):
            year, rep = futures[future]
            try:
                result = future.result()
                if not result["complete"]:
                    failed.append([year,rep,"incomplete_or_numerically_unusable"])
            except Exception as exc:
                failed.append([year,rep,type(exc).__name__+": "+str(exc)])
                print(traceback.format_exc(), flush=True)
    dump(root/"results/external_converged_run_summary.json",dict(finished_utc=now(),protocol_sha256=SEALED_PROTOCOL,
                                                      requested_jobs=jobs, failed_jobs=failed, complete=not failed))
    if failed:
        sys.exit(2)


if __name__ == "__main__":
    main()
