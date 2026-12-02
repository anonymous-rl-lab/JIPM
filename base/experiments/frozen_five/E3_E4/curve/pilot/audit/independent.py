"""Independently reconstruct endpoint-excluded predictions from raw measurements.

Uses direct squared Euclidean distances, a positive-definite solve and a separate
implementation of the residual curve. No modelling or training code is imported.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from scipy.special import expit
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
ARMS = ["A", "B", "C"]


def setup(root):
    base = root / "base/PaD"
    frame = pd.read_csv(base / "data/prepared/KEGG.csv")
    with np.load(base / "data/prepared/KEGG.npz") as archive:
        retained = dict(archive)
    original = pd.read_csv(base / "reference/jonikas/PaD_predictions.csv")
    original = original.set_index(["a", "b"]).loc[list(zip(frame.a, frame.b))]
    choices = json.loads((root / "base/results/jonikas/PaD_choices.json").read_text())
    reverse_index = {key: i for i, key in enumerate(zip(frame.a, frame.b))}
    swaps = [reverse_index[key] for key in zip(frame.b, frame.a)]
    assert max(abs(retained["xp"][swaps] - retained["xpr"]).ravel()) < 3e-14
    assert max(abs(retained["xd"][swaps] - retained["xdr"]).ravel()) < 3e-14
    assert np.array_equal(frame.label, retained["y"])
    residual = np.abs(frame.double - frame.expected_no_interaction).to_numpy()
    proximity = (abs(frame.double - frame.single_a) - abs(frame.double - frame.single_b)).to_numpy()
    original_rho = residual / (residual + 0.3)
    assert np.max(abs(np.nan_to_num(original_rho) - retained["xd"][:, 10])) < 2e-14
    assert np.array_equal(retained["odd"], retained["xd"][:, :8])
    current = retained["odd"][:, 7]
    stable = (np.abs(current) > .15) & (np.abs(current) < .98)
    scales = (proximity * original_rho)[stable] / np.arctanh(current[stable])
    scale = float(np.median(scales))
    assert np.max(abs(scales - scale)) < 2e-13
    return frame, retained, original, choices, swaps, residual, proximity, scale


def pair_kernel_score(retained, residual, proximity, scale, tr, te, weights, penalty, eta, gamma):
    mask = np.isfinite(residual) & (residual > 0)
    rho = np.zeros_like(residual)
    t = np.log(residual[mask] / .3)
    slopes = np.where(t < 0, np.exp(-gamma), np.exp(gamma))
    rho[mask] = expit(t * slopes - eta)
    xd = retained["xd"].copy()
    xd[:, 10] = rho
    xd[:, 7] = np.tanh(np.nan_to_num(proximity) * rho / scale)
    odd = xd[:, :8]
    column_rms = np.sqrt(np.mean(np.square(odd[tr]), axis=0))
    column_rms[column_rms < 1e-8] = 1
    odd = np.clip(odd / column_rms, -8, 8)
    odd /= np.sqrt(max(np.sum(odd[tr] ** 2, axis=1).mean(), 1e-8))
    p = retained["p"]
    p_rms = np.sqrt((p[tr] ** 2).mean())
    p = p / (p_rms if p_rms >= 1e-8 else 1)
    xp = retained["xp"]
    ids = np.r_[tr, te]
    joint = np.exp(-2 * (cdist(xp[ids], xp[tr], "sqeuclidean") / xp.shape[1] +
                         cdist(xd[ids], xd[tr], "sqeuclidean") / xd.shape[1]))
    K = (weights[0] * np.outer(p[ids], p[tr]) +
         weights[1] * (odd[ids] @ odd[tr].T) + weights[2] * joint)
    y = retained["y"][tr].astype(int)
    n = len(y)
    Ktrain = K[:n].copy()
    # n*lambda/sample_weight = 2*lambda*number in this label class.
    Ktrain[np.diag_indices(n)] += 2 * penalty * np.bincount(y)[y]
    alpha = solve(Ktrain, 2 * y - 1., assume_a="pos", check_finite=False)
    return K[n:] @ alpha


def inner_checks(frame, retained, choices, residual, prox, scale, params):
    # Use the only historical error and spread three further groups through the
    # lexically sorted outer groups, before inspecting alternative predictions.
    groups = sorted(rec["group"] for rec in choices)
    inspect = {groups[0], groups[len(groups)//2], groups[-1], "CWH41|ROT2"}
    records = []
    for rec in choices:
        outer_id = rec["group"]
        if outer_id not in inspect:
            continue
        a, b = outer_id.split("|")
        outer_allowed = ~(frame.a.isin([a, b]) | frame.b.isin([a, b])).to_numpy()
        validation_groups = frame[outer_allowed].groupby("pair", sort=False).indices
        for arm in ARMS:
            par = params.loc[outer_id, arm]
            validation = np.full(len(frame), np.nan)
            for v in validation_groups:
                c, d = v.split("|")
                test = np.flatnonzero(frame.pair == v)
                end = [a, b, c, d]
                train = np.flatnonzero(~(frame.a.isin(end) | frame.b.isin(end)))
                assert len(test) == 2 and outer_allowed[test].all()
                validation[test] = pair_kernel_score(
                    retained, residual, prox, scale, train, test, rec["weights"],
                    rec["regularization"], par.eta, par.gamma)
            assert np.isfinite(validation).tolist() == outer_allowed.tolist()
            y = retained["y"][outer_allowed]
            residual_sq = (validation[outer_allowed] - (2*y-1))**2
            mse = float((residual_sq[y == 0].mean() + residual_sq[y == 1].mean()) / 2)
            u = np.arange(1, 20) / 20.
            t = np.log(u/(1-u))
            h = expit(t * np.where(t < 0, np.exp(-par.gamma), np.exp(par.gamma)) - par.eta)
            penalty = float(.05 * np.mean((h - u)**2))
            discrepancy = abs(mse + penalty - par.final_objective)
            assert discrepancy < 2.e-7, (outer_id, arm, discrepancy)
            records.append(dict(pair=outer_id, arm=arm, n_observations=int(sum(outer_allowed)),
                                balanced_mse=mse, penalty=penalty, objective_error=discrepancy))
    return records


def ranking_changes(frame, scores, swap):
    y = frame.label.to_numpy()
    annotated = frame.groupby("pair").label.transform("max").to_numpy() == 1
    ledger = []
    for metric in ("F", "d"):
        b, c = scores["B"], scores["C"]
        if metric == "d":
            b, c = (b-b[swap])/2, (c-c[swap])/2
        for background, eligible in [("reverse_of_annotated", annotated),
                                     ("unannotated_background", ~annotated), ("all", np.ones_like(annotated))]:
            neg = (y == 0) & eligible
            change = (np.sign(c[y == 1, None] - c[neg][None, :]) -
                      np.sign(b[y == 1, None] - b[neg][None, :])) / 2
            ledger.append(dict(score=metric, negative_type=background, comparisons=int(change.size),
                               positive_changes=int((change > 0).sum()), negative_changes=int((change < 0).sum()),
                               net_concordance_units=float(change.sum())))
    return ledger


def main(root, baseline_only):
    frame, retained, original, choices, swaps, residual, prox, scale = setup(root)
    arms = ARMS[:1] if baseline_only else ARMS
    if not baseline_only:
        params = pd.read_csv(root / "model/results/params.csv").set_index(["pair_id", "arm"])
        results = pd.read_csv(root / "model/results/predictions.csv")
        results = results.set_index(["gene_a", "gene_b"]).loc[list(zip(frame.a, frame.b))]
    out = {arm: np.full(len(frame), np.nan) for arm in arms}
    full_checks = []
    for rec in choices:
        key = rec["group"]
        a, b = key.split("|")
        tr = np.flatnonzero(~(frame.a.isin([a, b]) | frame.b.isin([a, b])))
        te = np.flatnonzero(frame.pair == key)
        assert list(te) == rec["test_indices"] and len(tr) == rec["n_train"]
        for arm in arms:
            if arm == "A":
                eta = gamma = 0.
            else:
                row = params.loc[key, arm]
                eta, gamma = row.eta, row.gamma
                assert np.allclose([row.theta_P, row.theta_D, row.theta_J], rec["weights"], atol=1e-14)
                assert row["lambda"] == rec["regularization"]
                if arm == "B":
                    assert gamma == 0
            out[arm][te] = pair_kernel_score(retained, residual, prox, scale, tr, te,
                                              rec["weights"], rec["regularization"], eta, gamma)
    for arm in arms:
        f = out[arm]
        d = (f - f[swaps]) / 2
        assert np.isfinite(f).all()
        ref = original.score.to_numpy() if baseline_only else results["F_" + arm].to_numpy()
        max_error = float(np.max(np.abs(f - ref)))
        assert max_error < 5e-8, (arm, max_error)
        full_checks.append(dict(arm=arm, F_max_discrepancy=max_error,
                                F_AUROC=roc_auc_score(frame.label, f), d_AUROC=roc_auc_score(frame.label, d),
                                correct_annotated=int(sum(d[frame.label == 1] > 0))))
    err_a = max(abs(out["A"] - original.score.to_numpy()))
    assert err_a < 5e-8
    keys = ~frame.pair.duplicated()
    unique = residual[keys & np.isfinite(residual)]
    result = dict(scope="Independent direct outer scoring from raw local measurements", recovered_scale=scale,
                  n_ordered=len(frame), n_pairs=int(sum(keys)), n_observed=len(unique),
                  n_annotated_observed=int(sum((frame.label==1) & np.isfinite(residual))),
                  residual_min=float(unique.min()), residual_median=float(np.median(unique)), residual_max=float(unique.max()),
                  identity_vs_original_F_max_error=float(err_a), arms=full_checks)
    if not baseline_only:
        result["rank_change_definitions"] = {
            "score": "F is the ordered total score. d is half the forward minus reversed score.",
            "negative_type": "Each of 21 annotated forward records is compared to all reference negatives. The first stratum has the 21 reversed annotated orders, including reversals of other pairs. The second has both directions of 63 unannotated background pairs. All pools both strata.",
            "positive_changes": "Count of comparisons for which the neural model C improves concordance over B.",
            "negative_changes": "Count of comparisons for which C reduces concordance relative to B.",
            "net_concordance_units": "Change in the sum of concordance indicators across positive-negative comparisons, with ties worth 0.5. Divide the all-row net by 3087 for the difference in AUROC. Counts include many overlapping gene pairs; they are not independent relationships."
        }
        result["C_vs_B_rank_changes"] = ranking_changes(frame, out, swaps)
        result["inner_oof_checks"] = inner_checks(frame, retained, choices, residual, prox, scale, params)
    dest = root / "audit" / ("identity.json" if baseline_only else "independent.json")
    dest.write_text(json.dumps(result, indent=2) + "\n")
    print(dest.read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--baseline-only", action="store_true")
    args = parser.parse_args()
    main(args.root, args.baseline_only)
