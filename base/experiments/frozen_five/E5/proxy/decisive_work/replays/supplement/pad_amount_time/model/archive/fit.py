"""Fit matched additive and joint models in Hsp12 leave-both-genes-out folds."""

import argparse
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from scipy.linalg import eigh

from upstream import fit_pad as archived


PAIR = ["a", "b"]
TASKS = ["rate", "duration"]
RIDGES = np.array([0.00003, 0.0003, 0.003, 0.03, 0.3])


def load_inputs(directory):
    labels = pd.read_csv(directory / "practice_labels.csv")
    phenotypes = pd.read_csv(
        directory / "phenotypes.csv", usecols=PAIR + ["s_a_kcl", "s_b_kcl", "d_kcl"]
    ).rename(columns={"s_a_kcl": "s_a", "s_b_kcl": "s_b", "d_kcl": "d"})
    rows = labels.merge(phenotypes, on=PAIR, how="left", validate="many_to_one",
                        sort=False)
    if (len(rows) != 464 or rows.duplicated(PAIR + ["task"]).any()
            or not rows.a.lt(rows.b).all() or set(rows.task) != set(TASKS)
            or not rows.y.isin([-1, 1]).all() or not rows[["s_a","s_b","d"]].gt(0).all().all()):
        raise ValueError("Unexpected Hsp12 supervised rows.")
    sizes = rows.groupby(PAIR).size()
    if sizes.value_counts().to_dict() != {1: 176, 2: 144}:
        raise ValueError("Expected 176 single-readout and 144 dual-readout pairs.")
    if rows.groupby(PAIR).historical_partition.nunique().ne(1).any():
        raise ValueError("Historical partitions disagree across readouts.")
    with np.load(directory / "expression.npz", allow_pickle=False) as archive:
        keys = pd.MultiIndex.from_arrays([archive["u"], archive["v"]])
        ix = keys.get_indexer(pd.MultiIndex.from_frame(rows[PAIR]))
        if not keys.is_unique or (ix < 0).any():
            raise ValueError("Missing or ambiguous expression fingerprint.")
        p, pr = archive["xp"][ix], archive["xpr"][ix]
    if p.shape != (len(rows), 8) or not np.isfinite(p).all():
        raise ValueError("Expected eight finite expression coordinates.")
    reversed_p = p.copy()
    reversed_p[:, 0] *= -1
    np.testing.assert_allclose(reversed_p, pr, rtol=0, atol=1e-13)
    t = (rows.task.to_numpy() == "duration").astype(float)[:, None]
    return rows, p, pr, t


def projected_kernels(d, dr, p, pr, t, fit, query):
    """Odd projection under endpoint exchange; each unreversed kernel has unit diagonal."""
    kd = archived.rbf(d[query], d[fit])
    kdr = archived.rbf(dr[query], d[fit])
    kp = archived.rbf(p[query], p[fit])
    kpr = archived.rbf(pr[query], p[fit])
    kt = archived.rbf(t[query], t[fit])
    # Multiplying both components by kt gives each additive source readout specificity.
    add = (0.5 * (kp + kd) * kt - 0.5 * (kpr + kdr) * kt) / 2
    joint = (kd * kp * kt - kdr * kpr * kt) / 2
    return {"J": joint, "A": add}


def predict_grid(kernel, cross_kernel, train_y):
    np.testing.assert_allclose(kernel, kernel.T, atol=2e-13, rtol=0)
    eigenvalues, basis = eigh(kernel, check_finite=True, driver="evd")
    if eigenvalues[0] < -1e-9:
        raise ValueError("Projected kernel is not positive semidefinite.")
    eigenvalues = np.maximum(0, eigenvalues)
    denominator = eigenvalues[:, None] + len(train_y) * RIDGES
    weights = basis @ ((basis.T @ train_y)[:, None] / denominator)
    return cross_kernel @ weights


def fit_all(inputs):
    rows, p, pr, t = load_inputs(inputs)
    targets = rows.groupby(PAIR, sort=True).indices
    records = []
    for (a,b), pair_ix in targets.items():
        if len(pair_ix) == 1:
            continue
        exclude = rows.a.isin([a,b]) | rows.b.isin([a,b])
        fit = np.flatnonzero(~exclude.to_numpy())
        train = rows.iloc[fit]
        if {a, b} & (set(train.a) | set(train.b)):
            raise AssertionError("Training contains a held-out gene.")
        hold = rows.iloc[pair_ix].reset_index().set_index("task").loc[TASKS, "index"].to_numpy()
        d, dr, _, _ = archived.d_adapter(rows, fit)
        train_kernels = projected_kernels(d, dr, p, pr, t, fit, fit)
        test_kernels = projected_kernels(d, dr, p, pr, t, fit, hold)
        pair_sizes = train.groupby(PAIR).size()
        fold = dict(a=a, b=b, historical_partition=rows.historical_partition.iloc[hold[0]],
                    train_rows=len(fit), train_pairs=len(pair_sizes),
                    train_dual=int((pair_sizes == 2).sum()))
        for model in ("J", "A"):
            scores = predict_grid(train_kernels[model], test_kernels[model], train.y.to_numpy())
            for i, ridge in enumerate(RIDGES):
                records.append(dict(**fold, model=model, ridge=ridge,
                                    rate_score=scores[0, i], duration_score=scores[1, i]))
    output = pd.DataFrame.from_records(records)
    if (len(output) != 144 * 2 * len(RIDGES) or output.duplicated(PAIR + ["model", "ridge"]).any()
            or not np.isfinite(output[["rate_score", "duration_score"]]).all().all()):
        raise AssertionError("Incomplete fold predictions.")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path(__file__).resolve().parent / "inputs")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for scores.csv.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "scores.csv"
    if path.exists():
        parser.error(f"Choose a fresh output directory; {path} already exists.")
    scores = fit_all(args.inputs)
    scores.to_csv(path, index=False, float_format="%.17g", mode="x")
    print(f"Wrote {len(scores)} matched out-of-fold records to {path}.")


if __name__ == "__main__":
    main()
