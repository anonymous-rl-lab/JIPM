#!/usr/bin/env python3
"""Score the complete ATR v3 rerun only after all 22 jobs have finished.

Modes:
  python code/score_results.py --self-test
  python code/score_results.py --score

The self-test uses only small artificial arrays. It never opens benchmark
predictions or target files. Formal scoring requires all 22 completion files,
checks recorded hashes and split boundaries, and only then reads the target
file. OOF loss is averaged within pair across repeats BEFORE aggregation.
These conditional internal-validation intervals do not include uncertainty
from historical method development or repeated model selection.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["natural", "calibrated_natural", "D_HGB", "D_RBF", "E_only",
          "additive", "joint", "PaD", "additive_PC32", "joint_PC32", "PaD_PC32",
          "additive_PC64", "joint_PC64", "PaD_PC64"]
CONTRASTS = [("PaD", "additive"), ("joint", "additive"), ("PaD", "joint"),
             ("PaD", "D_RBF"), ("PaD", "D_HGB"),
             ("additive", "D_RBF"), ("additive", "D_HGB"),
             ("PaD_PC32", "additive_PC32"), ("joint_PC32", "additive_PC32"),
             ("PaD_PC64", "additive_PC64"), ("joint_PC64", "additive_PC64")]
DIRECTIONS = [(1, 2), (2, 1)]
METRICS = ["MSE", "MAE"]
GROUPS = ["primary_pair_test", "strict_gene_test", "bridge_secondary_only"]
DRAW_COUNT = 2000
BOOTSTRAP_SEED = 20261130


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def dump(obj, path: Path):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2,
                                   allow_nan=False) + "\n")


def stamp() -> str:
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()


def direction_name(input_rep: int, target_rep: int) -> str:
    return f"D{input_rep}_Y{target_rep}"


def relative_gain(candidate, baseline):
    c, b = np.asarray(candidate, dtype=float), np.asarray(baseline, dtype=float)
    if np.any(~np.isfinite(c)) or np.any(~np.isfinite(b)) or np.any(b <= 0):
        raise ValueError("Gain requires finite losses and strictly positive baseline loss")
    return 100.0 * (1.0 - c / b)


def expected_jobs(root: Path):
    specs = [root / "protocol/splits" / f"r{r}_f{f}.json"
             for r in range(2) for f in range(5)]
    specs.append(root / "protocol/splits/historical_split.json")
    jobs = []
    for specpath in specs:
        spec = json.loads(specpath.read_text())
        for inp, tar in DIRECTIONS:
            directory = root / "results" / f"{spec['name']}_D{inp}_Y{tar}"
            jobs.append(dict(directory=directory, spec=spec, input_rep=inp, target_rep=tar))
    assert len(jobs) == 22
    return jobs


def preflight(root: Path):
    """Check all completion sentinels before opening any prediction table."""
    jobs = expected_jobs(root)
    missing = [str(x["directory"] / "completion.json") for x in jobs
               if not (x["directory"] / "completion.json").is_file()]
    if missing:
        raise RuntimeError("Scoring blocked: all 22 jobs must complete. Missing:\n" + "\n".join(missing))
    protocol_path = root / "protocol/experiment_protocol_v3.json"
    protocol_hash = sha(protocol_path)
    numeric = json.loads(protocol_path.read_text())["numeric_audits"]
    pmanifest_path = root / "protocol/pre_run_manifest.json"
    pmanifest = json.loads(pmanifest_path.read_text())
    for entry in pmanifest["files"]:
        path = root / entry["path"]
        if not path.is_file() or path.stat().st_size != entry["size_bytes"] or sha(path) != entry["sha256"]:
            raise RuntimeError(f"Prepared source/protocol hash mismatch: {entry['path']}")
    completions = []
    for job in jobs:
        d, spec = job["directory"], job["spec"]
        c = json.loads((d / "completion.json").read_text())
        assert c["split"] == spec["name"]
        assert int(c["rep_input"]) == job["input_rep"]
        assert int(c["target_rep"]) == job["target_rep"]
        assert c["test_targets_loaded"] is False
        if c["protocol_sha256"] != protocol_hash:
            raise RuntimeError(f"Protocol changed after fitting began: {d.name}")
        bindings = {
            "outer_predictions.csv": "predictions_sha256",
            "fitted_models.pkl": "fitted_models_sha256",
            "all_inner_trials.csv": "all_inner_trials_sha256",
            "selected_configs.json": "selected_configs_sha256",
        }
        for filename, field in bindings.items():
            if sha(d / filename) != c[field]:
                raise RuntimeError(f"Recorded output hash mismatch: {d.name}/{filename}")
        labels = root / "protocol/training_labels" / f"{spec['name']}.csv"
        if sha(labels) != c["training_label_file_sha256"]:
            raise RuntimeError(f"Training-label hash mismatch: {d.name}")
        for filename, digest in c["source_code_sha256"].items():
            if sha(root / "code" / filename) != digest:
                raise RuntimeError(f"Fitting source no longer matches completion: {d.name}/{filename}")
        assert set(spec["inner_train"]).isdisjoint(spec["inner_dev"])
        assert set(spec["inner_train"]) | set(spec["inner_dev"]) == set(spec["outer_train"])
        assert set(spec["outer_train"]).isdisjoint(spec["outer_test"])
        assert set(spec["outer_train"]) | set(spec["outer_test"]) == set(spec["universe"])
        if c["max_ridge_residual"] > numeric["ridge_path_relative_residual_tolerance"]:
            raise RuntimeError(f"Numerical solve threshold exceeded: {d.name}")
        for err in c["swap_errors"]:
            if err["replay_max_abs"] > numeric["saved_predictor_replay_and_query_swap_max_absolute_tolerance"] or err["swap_max_abs"] > numeric["saved_predictor_replay_and_query_swap_max_absolute_tolerance"]:
                raise RuntimeError(f"Replay/swap threshold exceeded: {d.name}/{err['model']}")
        if not c.get("final_model_numerics"):
            raise RuntimeError(f"Missing final-model numerical audit: {d.name}")
        for model, num in c["final_model_numerics"].items():
            residual = num["solver_relative_residual"]
            collapse = num["basis_to_landmark_prediction_max_abs"]
            if not np.isfinite(residual) or residual > numeric["ridge_path_relative_residual_tolerance"]:
                raise RuntimeError(f"Final solver threshold exceeded: {d.name}/{model}")
            if not np.isfinite(collapse) or collapse > numeric["basis_to_landmark_collapse_max_absolute_tolerance"]:
                raise RuntimeError(f"Basis collapse threshold exceeded: {d.name}/{model}")
        job["completion"] = c
        completions.append({"job": d.name, **c})
    return jobs, completions, protocol_hash, sha(pmanifest_path), numeric


def load_validated_predictions(root: Path, jobs):
    features = pd.read_csv(root / "data/eligible_features.csv")
    metadata = features.set_index("row_id")
    frames, selected_rows = [], []
    required = {"row_id", "pair_id", "hgnc_a", "hgnc_b", "gene_a", "gene_b", "group",
                "split", "repeat", "fold", "kind", "input_rep", "target_rep", "model", "prediction"}
    for job in jobs:
        d, spec = job["directory"], job["spec"]
        p = pd.read_csv(d / "outer_predictions.csv")
        assert required <= set(p.columns), f"Prediction schema missing in {d.name}"
        assert set(p.model) == set(MODELS), f"Wrong model set in {d.name}"
        assert not p.duplicated(["row_id", "model"]).any(), f"Duplicate predictions in {d.name}"
        assert np.isfinite(p.prediction).all()
        for key in ["name", "repeat", "fold", "kind"]:
            column = "split" if key == "name" else key
            assert p[column].eq(spec[key]).all(), f"Bad {column} in {d.name}"
        assert p.input_rep.eq(job["input_rep"]).all() and p.target_rep.eq(job["target_rep"]).all()
        assert len(p) == len(spec["outer_test"]) * len(MODELS)
        for _, z in p.groupby("model", sort=False):
            assert set(z.row_id) == set(spec["outer_test"])
        aligned = metadata.loc[p.row_id]
        for key in ["pair_id", "hgnc_a", "hgnc_b", "gene_a", "gene_b", "group"]:
            assert np.array_equal(p[key].to_numpy(), aligned[key].to_numpy()), (d.name, key)
        frames.append(p)
        selected = json.loads((d / "selected_configs.json").read_text())
        assert set(selected) == set(MODELS)
        for model, cfg in selected.items():
            selected_rows.append({"job": d.name, "split": spec["name"], "kind": spec["kind"],
                                  "repeat": spec["repeat"], "fold": spec["fold"],
                                  "input_rep": job["input_rep"], "target_rep": job["target_rep"],
                                  "direction": direction_name(job["input_rep"], job["target_rep"]),
                                  "model": model, **cfg})
    predictions = pd.concat(frames, ignore_index=True)
    # Targets are opened only after all completion and prediction checks passed.
    targets = pd.read_csv(root / "data/all_targets_FOR_SCORING.csv")
    assert not targets.duplicated("row_id").any()
    assert len(targets) == len(features) == 24750
    assert np.array_equal(targets.sort_values("row_id").row_id.to_numpy(), features.row_id.to_numpy())
    for key in ["pair_id", "hgnc_a", "hgnc_b"]:
        assert np.array_equal(targets.sort_values("row_id")[key].to_numpy(), features[key].to_numpy())
    assert np.isfinite(targets[["rep1_target", "rep2_target"]].to_numpy()).all()
    p = predictions.merge(targets[["row_id", "rep1_target", "rep2_target"]],
                          on="row_id", how="left", validate="many_to_one")
    p["outcome"] = np.where(p.target_rep.eq(1), p.rep1_target, p.rep2_target)
    p["squared_loss"] = (p.outcome - p.prediction) ** 2
    p["absolute_loss"] = abs(p.outcome - p.prediction)
    assert np.isfinite(p[["outcome", "squared_loss", "absolute_loss"]].to_numpy()).all()
    cv = p[p.kind.eq("repeated_cv")].copy()
    main_ids = set(features.loc[features.group.isin(["train", "development", "primary_pair_test"]), "row_id"])
    assert len(main_ids) == 15750
    assert set(cv["repeat"]) == {0, 1}
    for (r, inp, tar, model), z in cv.groupby(["repeat", "input_rep", "target_rep", "model"]):
        assert not z.duplicated("row_id").any()
        assert set(z.row_id) == main_ids, (r, inp, tar, model)
    count = cv.groupby(["row_id", "input_rep", "target_rep", "model"]).size()
    assert count.eq(2).all() and len(count) == 15750 * len(DIRECTIONS) * len(MODELS)
    assert len(cv) == 15750 * 2 * len(DIRECTIONS) * len(MODELS)
    hist = p[p.kind.eq("historical_split_reanalysis")].copy()
    assert set(hist.group) == set(GROUPS)
    return p, cv, hist, features, targets, pd.DataFrame(selected_rows)


def aggregate_pair_losses(frame: pd.DataFrame):
    keys = ["row_id", "input_rep", "target_rep", "model"]
    out = frame.groupby(keys, sort=True, as_index=False).agg(
        squared_loss=("squared_loss", "mean"), absolute_loss=("absolute_loss", "mean"),
        prediction_mean=("prediction", "mean"), n_predictions=("prediction", "size"))
    return out


def loss_cube(pair_losses: pd.DataFrame, row_ids):
    """Return [direction, metric, pair, model] in fixed documented order."""
    row_ids = np.asarray(row_ids, dtype=int)
    cube = np.empty((2, 2, len(row_ids), len(MODELS)), dtype=float)
    for a, (inp, tar) in enumerate(DIRECTIONS):
        z = pair_losses[pair_losses.input_rep.eq(inp) & pair_losses.target_rep.eq(tar)]
        for k, field in enumerate(["squared_loss", "absolute_loss"]):
            mat = z.pivot(index="row_id", columns="model", values=field).reindex(index=row_ids, columns=MODELS)
            assert np.isfinite(mat.to_numpy()).all()
            cube[a, k] = mat.to_numpy()
    return cube


def node_bootstrap_means(values, gene_a, gene_b, draws=DRAW_COUNT, seed=BOOTSTRAP_SEED, batch=64):
    """Common paired node draws for every supplied loss column.

Each draw resamples G gene nodes with replacement and weights pair (i,j) by
multiplicity_i*multiplicity_j. Zero-total-weight draws, possible for tiny
artificial graphs, are discarded and regenerated. This almost never occurs
for the dense real-data universes, and any occurrence is reported.
"""
    v = np.asarray(values, dtype=float)
    assert v.ndim == 2 and len(v) == len(gene_a) == len(gene_b)
    assert np.isfinite(v).all()
    ga, gb = np.asarray(gene_a, dtype=str), np.asarray(gene_b, dtype=str)
    genes = np.unique(np.r_[ga, gb])
    idx = {g: i for i, g in enumerate(genes)}
    a, b = np.array([idx[g] for g in ga]), np.array([idx[g] for g in gb])
    assert (a != b).all() and len(genes) > 1
    rng = np.random.default_rng(seed)
    result = np.empty((draws, v.shape[1]), dtype=float)
    done, invalid = 0, 0
    while done < draws:
        n = min(batch, draws - done)
        nodes = rng.multinomial(len(genes), np.full(len(genes), 1.0 / len(genes)), size=n)
        w = nodes[:, a].astype(float) * nodes[:, b]
        den = w.sum(axis=1)
        valid = den > 0
        invalid += int((~valid).sum())
        if invalid > max(10000, 100 * draws):
            raise RuntimeError("Too many empty graph bootstrap draws")
        good = w[valid] @ v / den[valid, None]
        n_good = len(good)
        result[done:done+n_good] = good
        done += n_good
    return result, {"draws":draws, "seed":seed, "n_genes":len(genes),
                    "zero_weight_draws_discarded":invalid, "weight":"node_i * node_j",
                    "same_weights_for_all_loss_columns":True}


def metric_rows(cube, n_repeats: int, analysis: str, group: str = "main"):
    rows = []
    for a, (inp, tar) in enumerate(DIRECTIONS):
        for j, model in enumerate(MODELS):
            rows.append(dict(analysis=analysis, group=group, direction=direction_name(inp,tar),
                             input_rep=inp,target_rep=tar,model=model,n_pairs=cube.shape[2],
                             n_repeats=n_repeats,n_predictions=cube.shape[2]*n_repeats,
                             mse=float(cube[a,0,:,j].mean()),mae=float(cube[a,1,:,j].mean()),
                             loss_aggregation="mean of per-prediction losses within pair, then mean across pairs"))
    return rows


def contrast_rows_from_cube(cube, analysis: str, group: str = "main", extras=None):
    extras = extras or {}
    rows = []
    for a,(inp,tar) in enumerate(DIRECTIONS):
        for k, metric in enumerate(METRICS):
            for cand, base in CONTRASTS:
                ci,bi=MODELS.index(cand),MODELS.index(base)
                c,b=cube[a,k,:,ci],cube[a,k,:,bi]
                rows.append(dict(analysis=analysis,group=group,direction=direction_name(inp,tar),
                                 input_rep=inp,target_rep=tar,metric=metric,candidate=cand,baseline=base,
                                 n_pairs=len(c),candidate_loss=float(c.mean()),baseline_loss=float(b.mean()),
                                 absolute_loss_reduction=float((b-c).mean()),
                                 gain_percent=float(relative_gain(c.mean(),b.mean())),
                                 pair_benefit_fraction=float(np.mean(b>c)),**extras))
    return rows


def bootstrap_contrasts(cube, meta, analysis: str, group: str = "main"):
    # Column order is direction-major, then MSE/MAE, then model. One draw supplies
    # the same gene weights to every column, so every contrast remains paired.
    values = np.concatenate([cube[a,k] for a in range(2) for k in range(2)],axis=1)
    boot, info = node_bootstrap_means(values,meta.hgnc_a.to_numpy(),meta.hgnc_b.to_numpy())
    records = contrast_rows_from_cube(cube,analysis,group)
    M=len(MODELS)
    for record in records:
        a=DIRECTIONS.index((record["input_rep"],record["target_rep"]))
        k=METRICS.index(record["metric"])
        ci=a*2*M+k*M+MODELS.index(record["candidate"])
        bi=a*2*M+k*M+MODELS.index(record["baseline"])
        gains=relative_gain(boot[:,ci],boot[:,bi])
        delta=boot[:,bi]-boot[:,ci]
        lo,hi=np.quantile(gains,[.025,.975])
        dlo,dhi=np.quantile(delta,[.025,.975])
        record.update(ci95_low_percent=float(lo),ci95_high_percent=float(hi),
                      absolute_reduction_ci95_low=float(dlo),absolute_reduction_ci95_high=float(dhi),
                      bootstrap_draws=DRAW_COUNT,bootstrap_seed=BOOTSTRAP_SEED,
                      n_gene_nodes=info["n_genes"],
                      interval_scope="Conditional paired gene-node percentile interval; not full discovery-procedure uncertainty")
    return pd.DataFrame(records),info


def grouped_metrics_and_contrasts(cv, groupcols, analysis):
    metrics=[];contrasts=[]
    for keys,z in cv.groupby(groupcols,sort=True):
        if not isinstance(keys,tuple):keys=(keys,)
        extras=dict(zip(groupcols,keys))
        inp,tar=int(extras["input_rep"]),int(extras["target_rep"])
        losses=z.groupby("model")[["squared_loss","absolute_loss"]].mean().reindex(MODELS)
        n=z.row_id.nunique()
        for model in MODELS:
            metrics.append({"analysis":analysis,**extras,"direction":direction_name(inp,tar),
                            "model":model,"n_pairs":n,"mse":float(losses.loc[model,"squared_loss"]),
                            "mae":float(losses.loc[model,"absolute_loss"])})
        for field,metric in [("squared_loss","MSE"),("absolute_loss","MAE")]:
            for cand,base in CONTRASTS:
                c,b=float(losses.loc[cand,field]),float(losses.loc[base,field])
                contrasts.append({"analysis":analysis,**extras,"direction":direction_name(inp,tar),
                                  "candidate":cand,"baseline":base,"metric":metric,"n_pairs":n,
                                  "candidate_loss":c,"baseline_loss":b,"absolute_loss_reduction":b-c,
                                  "gain_percent":float(relative_gain(c,b))})
    return pd.DataFrame(metrics),pd.DataFrame(contrasts)


def pair_benefits(cv, pair_losses, meta, targets, cube):
    ids=meta.row_id.to_numpy()
    out=meta[["row_id","pair_id","hgnc_a","hgnc_b","gene_a","gene_b","group"]].copy().set_index("row_id")
    t=targets.set_index("row_id").loc[ids]
    out["rep1_target"]=t.rep1_target;out["rep2_target"]=t.rep2_target
    columns={}
    for a,(inp,tar) in enumerate(DIRECTIONS):
        arm=direction_name(inp,tar)
        z=pair_losses[pair_losses.input_rep.eq(inp)&pair_losses.target_rep.eq(tar)]
        pred=z.pivot(index="row_id",columns="model",values="prediction_mean").reindex(index=ids,columns=MODELS)
        for j,model in enumerate(MODELS):
            columns[f"{model}_mean_squared_loss_{arm}"]=cube[a,0,:,j]
            columns[f"{model}_mean_absolute_loss_{arm}"]=cube[a,1,:,j]
            columns[f"{model}_prediction_mean_DESCRIPTIVE_ONLY_{arm}"]=pred[model].to_numpy()
        for cand,base in CONTRASTS:
            columns[f"{cand}_vs_{base}_delta_squared_loss_{arm}"]=cube[a,0,:,MODELS.index(base)]-cube[a,0,:,MODELS.index(cand)]
        for r in [0,1]:
            q=cv[cv.input_rep.eq(inp)&cv.target_rep.eq(tar)&cv["repeat"].eq(r)]
            mse=q.pivot(index="row_id",columns="model",values="squared_loss").reindex(index=ids,columns=MODELS)
            for model in ["additive","joint","PaD"]:
                columns[f"{model}_squared_loss_{arm}_repeat{r}"]=mse[model].to_numpy()
            for cand,base in [("PaD","additive"),("joint","additive"),("PaD","joint")]:
                columns[f"{cand}_vs_{base}_delta_squared_loss_{arm}_repeat{r}"]=(mse[base]-mse[cand]).to_numpy()
    for j,model in enumerate(MODELS):
        columns[f"{model}_squared_loss_MEAN_OF_BOTH_DIRECTIONS"]=cube[:,0,:,j].mean(axis=0)
    for cand,base in CONTRASTS:
        columns[f"{cand}_vs_{base}_delta_squared_loss_MEAN_OF_BOTH_DIRECTIONS"]=(cube[:,0,:,MODELS.index(base)]-cube[:,0,:,MODELS.index(cand)]).mean(axis=0)
    return pd.concat([out,pd.DataFrame(columns,index=out.index)],axis=1).reset_index()


def sensitivity_tables(cube,meta):
    genes=np.unique(np.r_[meta.hgnc_a.to_numpy(),meta.hgnc_b.to_numpy()])
    leave=[]
    for gene in genes:
        keep=~(meta.hgnc_a.eq(gene)|meta.hgnc_b.eq(gene)).to_numpy()
        leave.extend(contrast_rows_from_cube(cube[:,:,keep,:],"leave_one_gene_associations_out",
                                            extras={"removed_gene":gene,"n_removed_pairs":int((~keep).sum()),
                                                    "diagnostic_only":True,"retrained":False}))
    leave=pd.DataFrame(leave)
    summary=leave.groupby(["direction","input_rep","target_rep","metric","candidate","baseline"],as_index=False).agg(
        n_gene_deletions=("gain_percent","size"),gain_min_percent=("gain_percent","min"),
        gain_max_percent=("gain_percent","max"),gain_mean_percent=("gain_percent","mean"),
        positive_fraction=("gain_percent",lambda x:float(np.mean(x>0))),
        minimum_remaining_pairs=("n_pairs","min"),maximum_remaining_pairs=("n_pairs","max"))
    summary["diagnostic_only"]=True;summary["retrained"]=False
    # One fixed mask for all models, both directions, and both loss metrics.
    pooled_additive=cube[:,0,:,MODELS.index("additive")].mean(axis=0)
    nremove=int(np.ceil(.01*len(meta)))
    order=np.lexsort((meta.row_id.to_numpy(),-pooled_additive))
    removed=order[:nremove];keep=np.ones(len(meta),dtype=bool);keep[removed]=False
    trim=pd.DataFrame(contrast_rows_from_cube(cube[:,:,keep,:],"remove_top_1pct_additive_loss_pairs",
                      extras={"n_removed_pairs":nremove,"mask_reference":"additive mean squared loss averaged over both repeats and both directions",
                              "same_mask_for_all_models_directions_and_metrics":True,"diagnostic_only":True,"retrained":False}))
    excluded=meta.iloc[removed][["row_id","pair_id","hgnc_a","hgnc_b","gene_a","gene_b"]].copy()
    excluded["pooled_additive_squared_loss"]=pooled_additive[removed]
    excluded["deletion_rank"]=np.arange(1,nremove+1)
    return leave,summary,trim,excluded


def audit_summary(jobs,completions,cv,hist,selected,numeric):
    replay=[x for c in completions for x in c.get("swap_errors",[])]
    final_numeric=[n for c in completions for n in c["final_model_numerics"].values()]
    out={"all_expected_jobs":22,"all_22_completion_and_output_hashes_verified":True,
         "cv_jobs":20,"historical_jobs":2,"cv_prediction_rows":len(cv),
         "historical_prediction_rows":len(hist),"models_per_job":len(MODELS),
         "main_pairs_per_direction":15750,"repeats_per_pair":2,
         "all_outer_targets_absent_from_fitting":all(c["test_targets_loaded"] is False for c in completions),
         "maximum_inner_ridge_relative_residual":float(max(c["max_ridge_residual"] for c in completions)),
         "maximum_saved_predictor_replay_error":float(max(x["replay_max_abs"] for x in replay)),
         "maximum_swap_error":float(max(x["swap_max_abs"] for x in replay)),
         "maximum_final_solver_relative_residual":float(max(n["solver_relative_residual"] for n in final_numeric)),
         "maximum_basis_to_landmark_collapse_error":float(max(n["basis_to_landmark_prediction_max_abs"] for n in final_numeric)),
         "numeric_thresholds_from_current_protocol":numeric,
         "implementation_debug_archives_excluded_from_expected_jobs":True,
         "basis_collapse_note":"Basis collapse and saved-predictor replay are distinct checks. Full job completion audits are retained below; collapse maxima are reported only when provided there.",
         "total_candidate_configurations":int(sum(c["n_candidates"] for c in completions)),
         "total_recorded_inner_trials":int(sum(c["n_alpha_trials"] for c in completions)),
         "selected_configuration_rows":len(selected),"full_job_audits":completions}
    return out


def stability_summary(fold_contrasts,repeat_contrasts,aggregate):
    out=[]
    for keys,z in fold_contrasts.groupby(["direction","metric","candidate","baseline"],sort=True):
        arm,metric,cand,base=keys
        r=repeat_contrasts[repeat_contrasts.direction.eq(arm)&repeat_contrasts.metric.eq(metric)&repeat_contrasts.candidate.eq(cand)&repeat_contrasts.baseline.eq(base)]
        a=aggregate[aggregate.direction.eq(arm)&aggregate.metric.eq(metric)&aggregate.candidate.eq(cand)&aggregate.baseline.eq(base)]
        assert len(z)==10 and len(r)==2 and len(a)==1
        out.append(dict(direction=arm,metric=metric,candidate=cand,baseline=base,
                        n_folds=10,n_positive_folds=int((z.gain_percent>0).sum()),
                        fold_gain_min_percent=float(z.gain_percent.min()),fold_gain_max_percent=float(z.gain_percent.max()),
                        per_repeat_gain_percent={str(int(x["repeat"])):float(x["gain_percent"]) for x in r.to_dict("records")},
                        pooled_gain_percent=float(a.gain_percent.iloc[0]),
                        conditional_ci95_percent=[float(a.ci95_low_percent.iloc[0]),float(a.ci95_high_percent.iloc[0])]))
    return {"folds_and_directions_are_not_independent_samples":True,
            "positive_fold_counts_are_descriptive_not_p_values":True,"contrasts":out}


def score(root: Path,outdir: Path,force=False):
    if outdir.exists() and any(outdir.iterdir()) and not force:
        raise RuntimeError(f"Refusing to overwrite existing scores without --force: {outdir}")
    jobs,completions,protocol_hash,preparation_hash,numeric=preflight(root)
    print("All 22 completion files and recorded hashes verified; reading prediction tables and targets.",flush=True)
    p,cv,hist,features,targets,selected=load_validated_predictions(root,jobs)
    temp=Path(tempfile.mkdtemp(prefix="atr_scoring_",dir=root))
    ids=np.sort(cv.row_id.unique());meta=features.set_index("row_id").loc[ids].reset_index()
    pp=aggregate_pair_losses(cv);assert pp.n_predictions.eq(2).all()
    cube=loss_cube(pp,ids)
    pd.DataFrame(metric_rows(cube,2,"repeated_grouped_cv")).to_csv(temp/"aggregate_metrics.csv",index=False)
    folded,foldcontr=grouped_metrics_and_contrasts(cv,["input_rep","target_rep","repeat","fold"],"outer_fold")
    repeated,repcontr=grouped_metrics_and_contrasts(cv,["input_rep","target_rep","repeat"],"outer_repeat")
    folded.to_csv(temp/"fold_metrics.csv",index=False);foldcontr.to_csv(temp/"fold_contrasts.csv",index=False)
    repeated.to_csv(temp/"repeat_metrics.csv",index=False);repcontr.to_csv(temp/"repeat_contrasts.csv",index=False)
    aggregate,bootinfo=bootstrap_contrasts(cube,meta,"repeated_grouped_cv")
    aggregate.to_csv(temp/"paired_gain_bootstrap.csv",index=False)
    print("Repeated-CV aggregate and paired gene-node intervals completed.",flush=True)
    pair_benefits(cv,pp,meta,targets,cube).to_csv(temp/"pairwise_benefits.csv",index=False)
    histmetrics=[];histcontr=[];histboot={}
    for group in GROUPS:
        z=hist[hist.group.eq(group)];hids=np.sort(z.row_id.unique())
        hm=features.set_index("row_id").loc[hids].reset_index()
        hp=aggregate_pair_losses(z);assert hp.n_predictions.eq(1).all()
        hc=loss_cube(hp,hids)
        histmetrics.extend(metric_rows(hc,1,"historical_split_reanalysis",group))
        contrasts,info=bootstrap_contrasts(hc,hm,"historical_split_reanalysis",group)
        histcontr.append(contrasts);histboot[group]=info
    pd.DataFrame(histmetrics).to_csv(temp/"historical_reanalysis_metrics.csv",index=False)
    pd.concat(histcontr,ignore_index=True).to_csv(temp/"historical_reanalysis_contrasts.csv",index=False)
    leave,lsum,trim,removed=sensitivity_tables(cube,meta)
    leave.to_csv(temp/"leave_one_gene_out_contrasts.csv",index=False)
    lsum.to_csv(temp/"leave_one_gene_out_summary.csv",index=False)
    trim.to_csv(temp/"top1pct_loss_removal_contrasts.csv",index=False)
    removed.to_csv(temp/"top1pct_loss_removed_pairs.csv",index=False)
    selected.to_csv(temp/"selected_configs_summary.csv",index=False)
    selected[selected.kind.eq("repeated_cv")].groupby(["direction","model","pca","m"],dropna=False).size().reset_index(name="n_folds").to_csv(temp/"selected_representation_capacity_counts.csv",index=False)
    audit=audit_summary(jobs,completions,cv,hist,selected,numeric)
    dump(audit,temp/"solver_replay_audit_summary.json")
    dump(stability_summary(foldcontr,repcontr,aggregate),temp/"stability_summary.json")
    dump({"main_repeated_cv":bootinfo,"historical_by_group":histboot,
          "scope":"Conditional on the current fitted predictors and selected reanalysis pipeline; no independent-fold t tests or p values are calculated",
          "pair_loss_aggregation":"mean of the two repeat-specific squared or absolute errors, not error of the averaged prediction",
          "prediction_mean_columns":"Descriptive only; never used for scoring or uncertainty",
          "extreme_pair_diagnostic":"One common mask: remove the largest 1% of pair-level additive squared losses averaged over both repeats and directions. All models, arms and metrics share the mask; no retraining and no selection.",
          "leave_one_gene_out_diagnostic":"Remove all pairs touching each gene, recompute gains using saved OOF losses; no model retraining; examines concentration of observed gains"},temp/"statistical_methods.json")
    counts={"main_pairs":len(ids),"main_genes":len(set(meta.hgnc_a)|set(meta.hgnc_b)),
            "eligible_pairs":len(features),"directions":2,"repeats":2,"folds_per_repeat":5,
            "models_per_job":len(MODELS),"cv_prediction_rows":len(cv),"historical_prediction_rows":len(hist),
            "all_prediction_rows":len(p),"historical_pair_counts":hist.groupby("group").row_id.nunique().astype(int).to_dict(),
            "top1pct_common_mask_removed_pairs":len(removed)}
    dump(counts,temp/"counts.json")
    manifest={"created_at_Asia_Shanghai":stamp(),"status":"complete",
              "source_protocol_sha256":protocol_hash,"source_preparation_manifest_sha256":preparation_hash,
              "scoring_code_sha256":sha(Path(__file__)),
              "target_file_sha256":sha(root/"data/all_targets_FOR_SCORING.csv"),
              "all_22_jobs_completed_before_target_read":True,
              "all_predictions_and_estimators_hash_verified":True,
              "bootstrap_seed":BOOTSTRAP_SEED,"bootstrap_draws":DRAW_COUNT,
              "files":[{"path":x.name,"size_bytes":x.stat().st_size,"sha256":sha(x)} for x in sorted(temp.iterdir()) if x.is_file()]}
    dump(manifest,temp/"scoring_manifest.json")
    if outdir.exists():
        if any(outdir.iterdir()):
            backup=root/(outdir.name+"_previous_"+datetime.now().strftime("%Y%m%d_%H%M%S"))
            outdir.rename(backup)
        else:outdir.rmdir()
    temp.rename(outdir)
    print(json.dumps({"scoring_complete":str(outdir),"counts":counts},ensure_ascii=False),flush=True)


def self_test():
    """Meaningful numerical checks with artificial data only."""
    # Averaging predictions changes the estimand: the scorer must average losses.
    toy=pd.DataFrame({"row_id":[0,0,1,1],"input_rep":[1]*4,"target_rep":[2]*4,
                      "model":["PaD"]*4,"prediction":[0.,2.,2.,4.],"outcome":[0.,0.,1.,1.]})
    toy["squared_loss"]=(toy.prediction-toy.outcome)**2
    toy["absolute_loss"]=abs(toy.prediction-toy.outcome)
    pp=aggregate_pair_losses(toy)
    assert np.allclose(pp.squared_loss,[2.,5.])
    assert np.allclose(pp.prediction_mean,[1.,3.])
    assert not np.allclose(pp.squared_loss,(pp.prediction_mean-np.array([0.,1.]))**2)
    # Common weights preserve exact proportional improvement in every draw,
    # including distinct outcome scales in the two repeat directions.
    base=np.array([1.,4.,9.]);values=np.c_[base,.5*base,3*base,1.5*base]
    boot,info=node_bootstrap_means(values,np.array(["A","A","B"]),np.array(["B","C","C"]),draws=2000,seed=17)
    assert np.allclose(relative_gain(boot[:,1],boot[:,0]),50.)
    assert np.allclose(relative_gain(boot[:,3],boot[:,2]),50.)
    replay,_=node_bootstrap_means(values,np.array(["A","A","B"]),np.array(["B","C","C"]),draws=2000,seed=17)
    assert np.array_equal(boot,replay)
    assert np.allclose(relative_gain(np.array([1.,4.]),np.array([2.,2.])),[50.,-100.])
    # Explicit endpoint weights demonstrate shared-node pairing.
    nodes=np.array([[1.,1.,1.],[2.,1.,0.],[0.,2.,1.]])
    weights=nodes[:,[0,0,1]]*nodes[:,[1,2,2]]
    expected=np.array([(1+4+9)/3,1.,9.])
    got=weights@base/weights.sum(axis=1)
    assert np.allclose(got,expected)
    print(json.dumps({"self_test":"PASS","artificial_arrays_only":True,
                      "formal_predictions_or_targets_read":False,
                      "checks":["average_losses_not_predictions","common_node_weights_preserve_pairing",
                                "bootstrap_seed_replay","relative_gain_sign_and_scale","shared_endpoint_weights"],
                      "toy_bootstrap_zero_weight_draws_discarded":info["zero_weight_draws_discarded"]},indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test",action="store_true")
    mode.add_argument("--score",action="store_true")
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--force",action="store_true")
    parser.add_argument("--threads",type=int,default=2)
    args=parser.parse_args()
    with threadpool_limits(limits=args.threads):
        if args.self_test:self_test()
        else:
            root=args.root.resolve();out=(args.out or root/"scoring").resolve()
            score(root,out,args.force)

if __name__=="__main__":
    main()
