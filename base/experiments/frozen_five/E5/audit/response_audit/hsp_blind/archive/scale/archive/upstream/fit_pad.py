"""Predict the masking endpoint from the independent Hsp12 reporter and frozen P.

This is the pure-joint (J) Gaussian ridge branch of PaD v36, with a GFP-specific
D adapter, an optional task kernel and training-only feature scales. A positive
canonical score predicts the first ORF. The fitter takes no test labels.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
from scipy.linalg import eigh, solve
from scipy.spatial.distance import cdist


LAMBDAS = np.array([.00003, .0003, .003, .03, .3])
TASKS = ["rate", "duration"]
ARMS = ["D", "D_T", "P_D", "P_D_T"]
TOL = 1e-10


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rbf(x, y):
    return np.exp(-cdist(x, y, metric="sqeuclidean") / (2 * .5**2 * x.shape[1]))


def d_adapter(rows, i):
    # All scales are based on unique training endpoints or unique training pairs.
    unique = rows.iloc[i].drop_duplicates(["a", "b"])
    single1 = unique[["a", "s_a"]].set_axis(["orf", "s"], axis=1)
    single2 = unique[["b", "s_b"]].set_axis(["orf", "s"], axis=1)
    singles = pd.concat([single1, single2])
    assert singles.groupby("orf").s.nunique().eq(1).all()
    unit = float(singles.drop_duplicates("orf").s.median())
    a, b, z = rows[["s_a", "s_b", "d"]].to_numpy().T / unit
    qa, qb = abs(z-a), abs(z-b)
    raw = np.column_stack([a-b, a*a-b*b, (a-b)/(abs(a)+abs(b)+.1),
                          qa-qb, np.logaddexp(0., qa)-np.logaddexp(0., qb),
                          abs(a-b), (a+b)/2, z, np.minimum(qa, qb)])
    scale = np.sqrt(np.mean(raw[unique.index]**2, axis=0))
    scale[scale < 1e-8] = 1.
    d = np.tanh(raw / scale)
    dr = d.copy()
    dr[:, :5] *= -1
    return d, dr, unit, scale


def kernels(d, dr, p, pr, t, arm, fit, predict):
    k = rbf(d[predict], d[fit])
    kr = rbf(dr[predict], d[fit])
    if arm.startswith("P_"):
        k *= rbf(p[predict], p[fit])
        kr *= rbf(pr[predict], p[fit])
    if arm.endswith("_T"):
        task_k = rbf(t[predict], t[fit])
        k *= task_k
        kr *= task_k
    return k, kr


def solve_grid(rows, p, pr, t, arm, fit, predict, adapter, verify=False):
    d, dr, _, _ = adapter
    k, kr = kernels(d, dr, p, pr, t, arm, fit, fit)
    v, vr = kernels(d, dr, p, pr, t, arm, fit, predict)
    odd = (k-kr)/2
    np.testing.assert_allclose(odd, odd.T, atol=2e-13, rtol=0.)
    eigen, u = eigh(odd, check_finite=False, driver="evd")
    assert eigen.min() > -1e-9
    eigen = np.maximum(eigen, 0.)
    y = rows.y.to_numpy()[fit]
    assert np.isin(y, [-1, 1]).all()
    n = len(fit)
    weight = u@((u.T@y)[:, None]/(eigen[:, None] + n*LAMBDAS))
    result = ((v-vr)/2)@weight
    if verify:
        # The orientation projection must equal an explicit fit on both orders.
        mirror = np.block([[k, kr], [kr, k]])
        for j, reg in enumerate(LAMBDAS):
            w = solve(mirror + 2*n*reg*np.eye(2*n), np.r_[y, -y], assume_a="pos")
            np.testing.assert_allclose(result[:, j], np.c_[v, vr]@w,
                                       rtol=1e-7, atol=1e-10)
        np.testing.assert_allclose(-result, ((vr-v)/2)@weight, atol=1e-13)
    return result


def select(scores, y, groups):
    """Hsp12 adaptation: joint accuracy on 52 dual-label OOF pairs, plus 280-row MSE."""
    assert np.isfinite(scores).all()
    individual = (scores*y[:, None] > TOL)
    count = pd.Series(groups).value_counts()
    both = count.index[count == 2]
    assert len(both) == 52 and len(y) == 280
    masks = np.vstack([np.all(individual[groups == key], axis=0) for key in both]).astype(float)
    acc = masks.mean(axis=0)
    loss = ((scores-y[:, None])**2).mean(axis=0)
    best = min(range(len(LAMBDAS)), key=lambda j: (-acc[j], loss[j], -LAMBDAS[j], j))
    gap = acc[best] - acc
    se = (masks[:, best, None] - masks).std(axis=0, ddof=1)/np.sqrt(len(both))
    eligible = gap <= se+1e-12
    chosen = min(np.flatnonzero(eligible), key=lambda j: (-LAMBDAS[j], -acc[j], loss[j], j))
    grid = pd.DataFrame(dict(lambda_ridge=LAMBDAS, inner_both_correct=masks.sum(axis=0).astype(int),
                             inner_both_total=len(both), inner_both_accuracy=acc,
                             inner_row_accuracy=individual.mean(axis=0), inner_mse=loss,
                             gap_from_best=gap, paired_se=se, eligible=eligible,
                             best=np.arange(len(LAMBDAS))==best,
                             selected=np.arange(len(LAMBDAS))==chosen))
    return chosen, grid


def load(root):
    inputs = root/"inputs"
    train = pd.read_csv(inputs/"train.csv")
    hold = pd.read_csv(inputs/"test_pairs.csv")
    assert list(train) == ["a", "b", "task", "y"] and list(hold) == ["a", "b"]
    assert train.groupby("task").size().to_dict() == {"rate":152, "duration":128}
    assert len(train.drop_duplicates(["a","b"])) == 228 and len(hold.drop_duplicates()) == 36
    assert not train.duplicated(["a", "b", "task"]).any()
    assert not (set(train.a)|set(train.b)) & (set(hold.a)|set(hold.b))
    test = hold.merge(pd.DataFrame({"task": TASKS}), how="cross")
    phen = pd.read_csv(inputs/"phenotype.csv", usecols=["a","b","s_a","s_b","d"])
    rows = pd.concat([train, test], ignore_index=True).merge(phen, on=["a","b"], how="left",
                                                             validate="many_to_one", sort=False)
    assert (rows.a < rows.b).all() and rows.iloc[len(train):].y.isna().all()
    assert rows[["s_a","s_b","d"]].gt(0).all().all()
    with np.load(inputs/"expression.npz", allow_pickle=False) as z:
        index = pd.MultiIndex.from_arrays([z["u"], z["v"]])
        pos = index.get_indexer(pd.MultiIndex.from_frame(rows[["a", "b"]]))
        assert (pos >= 0).all() and index.is_unique
        p, pr = z["xp"][pos], z["xpr"][pos]
    assert p.shape == (len(rows), 8) and np.isfinite(p).all()
    expected = p.copy()
    expected[:, 0] *= -1
    np.testing.assert_allclose(expected, pr, atol=1e-13, rtol=0)
    t = (rows.task.to_numpy() == "duration").astype(float)[:, None]
    return train, rows, p, pr, t


def main(root):
    train, rows, p, pr, t = load(root)
    n = len(train)
    dev, test = np.arange(n), np.arange(n, len(rows))
    keys = rows.a+"|"+rows.b
    estimates = {arm: np.full((n, len(LAMBDAS)), np.nan) for arm in ARMS}
    foldlog = []
    for (a,b), hold in train.groupby(["a","b"], sort=True).indices.items():
        fit = np.flatnonzero(~train.a.isin([a,b]) & ~train.b.isin([a,b]))
        assert not np.intersect1d(fit, hold).size
        assert not {a,b} & (set(train.a.iloc[fit])|set(train.b.iloc[fit]))
        adapter = d_adapter(rows, fit)
        foldlog.append({"a":a,"b":b,"n_train_rows":len(fit),"n_validation_rows":len(hold)})
        for arm in ARMS:
            estimates[arm][hold] = solve_grid(rows, p, pr, t, arm, fit, hold, adapter)
    results, choices, selected = [], [], {}
    development_scores = []
    adapter = d_adapter(rows, dev)
    for arm in ARMS:
        for j, reg in enumerate(LAMBDAS):
            development_scores.append(train.assign(model=arm, lambda_ridge=reg, score=estimates[arm][:, j]))
        choice, grid = select(estimates[arm], train.y.to_numpy(), keys.to_numpy()[:n])
        selected[arm] = float(LAMBDAS[choice])
        choices.append(grid.assign(model=arm))
        score = solve_grid(rows, p, pr, t, arm, dev, test, adapter, verify=True)[:, choice]
        score[np.abs(score) <= TOL] = 0.
        subset = rows.loc[test, ["a","b","task"]].assign(model=arm, score=score)
        if not arm.endswith("_T"):
            assert subset.groupby(["a", "b"]).score.nunique().eq(1).all()
        results.append(subset)
    diagnostics = root/"diagnostics"
    predictions = root/"predictions"
    diagnostics.mkdir(parents=True, exist_ok=True)
    predictions.mkdir(parents=True, exist_ok=True)
    out = predictions/"pad.csv"
    if out.exists():
        raise FileExistsError(f"Existing predictions: {out}; replay into a fresh root")
    pd.concat(results, ignore_index=True).to_csv(out, index=False, float_format="%.17g")
    pd.concat(choices, ignore_index=True).to_csv(diagnostics/"pad_inner_grid.csv", index=False)
    pd.concat(development_scores, ignore_index=True).to_csv(diagnostics/"pad_oof.csv", index=False, float_format="%.17g")
    pd.DataFrame(foldlog).to_csv(diagnostics/"pad_inner_folds.csv", index=False)
    manifest = {"model":"PaD v36 J (pure joint Gaussian), new GFP adapter",
                "lambda":selected, "kernel_width":.5, "test_truth_rows_read":0,
                "development_rows":n, "development_pairs":len(foldlog), "heldout_pairs":36,
                "mirrored_dual_verified_all_lambdas":True, "test_scores":len(test)*len(ARMS),
                "gfp_unit_train_median":adapter[2], "gfp_rms":adapter[3].tolist(),
                "input_sha256":{f:sha256(root/"inputs"/f)
                                for f in ["train.csv","test_pairs.csv","phenotype.csv","expression.npz"]},
                "code_sha256":sha256(Path(__file__)), "prediction_sha256":sha256(out)}
    (diagnostics/"pad_fit.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path(__file__).resolve().parents[1])
    main(parser.parse_args().root)
