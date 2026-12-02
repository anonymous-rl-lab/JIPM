"""Nested leave-both-genes-out calibration of historical Hsp12 readout contrast."""

import argparse
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.optimize import brentq
from scipy.special import expit

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "archive"))
import fit as matched

RIDGE = 0.3
MODELS = ("A", "J")
TASKS = ("rate", "duration")
TOL = 1e-12


class HistoricalDesign:
    def __init__(self, inputs):
        rows, p, pr, t = matched.load_inputs(inputs)
        self.rows = rows
        self.y = rows.y.to_numpy()
        self.genes = sorted(set(rows.a) | set(rows.b))
        self.vocab = {gene: i for i, gene in enumerate(self.genes)}
        self.a = rows.a.map(self.vocab).to_numpy()
        self.b = rows.b.map(self.vocab).to_numpy()
        self.singles = np.full(len(self.genes), np.nan)
        self.singles[self.a] = rows.s_a
        np.testing.assert_allclose(self.singles[self.a], rows.s_a)
        self.singles[self.b] = rows.s_b
        np.testing.assert_allclose(self.singles[self.a], rows.s_a)
        np.testing.assert_allclose(self.singles[self.b], rows.s_b)
        self.phenotypes = rows[["s_a", "s_b", "d"]].to_numpy()
        self.first = ~rows.duplicated(["a", "b"]).to_numpy()
        rbf = matched.archived.rbf
        self.kp, self.kpr, self.kt = rbf(p, p), rbf(pr, p), rbf(t, t)
        self.dual = []
        for _, observations in rows.groupby(["a", "b"], sort=True):
            if len(observations) == 2:
                ordered = observations.reset_index().set_index("task")
                self.dual.append(ordered.loc[list(TASKS), "index"].to_numpy())
        self.dual = np.array(self.dual)
        self.pairs = [(self.a[i], self.b[i]) for i in self.dual[:, 0]]

    def train_predict(self, excluded, predict):
        training_mask = ~np.isin(self.a, excluded) & ~np.isin(self.b, excluded)
        fit = np.flatnonzero(training_mask)
        train_genes = np.unique(np.r_[self.a[fit], self.b[fit]])
        unit = np.median(self.singles[train_genes])
        a, b, z = (self.phenotypes / unit).T
        qa, qb = abs(z - a), abs(z - b)
        raw = np.column_stack(
            [a-b, a*a-b*b, (a-b)/(abs(a)+abs(b)+0.1), qa-qb,
             np.logaddexp(0, qa)-np.logaddexp(0, qb), abs(a-b), (a+b)/2,
             z, np.minimum(qa, qb)]
        )
        scale = np.sqrt(np.mean(raw[training_mask & self.first]**2, axis=0))
        scale[scale < 1e-8] = 1
        d = np.tanh(raw / scale)
        dr = d.copy()
        dr[:, :5] *= -1
        query = np.r_[fit, predict]
        ix = np.ix_(query, fit)
        rbf = matched.archived.rbf
        kd, kdr = rbf(d[query], d[fit]), rbf(dr[query], d[fit])
        kp, kpr, kt = self.kp[ix], self.kpr[ix], self.kt[ix]
        kernels = [(kp + kd - kpr - kdr) * kt / 4, (kd * kp - kdr * kpr) * kt / 2]
        estimates = []
        for k in kernels:
            train_k = k[:len(fit)].copy()
            train_k.flat[::len(fit)+1] += len(fit) * RIDGE
            weights = solve(train_k, self.y[fit], assume_a="pos", check_finite=False)
            estimates.append((k[len(fit):] @ weights).reshape(-1, 2))
        return np.array(estimates), len(fit)


def contrasts(scores):
    rate, duration = scores.T
    return (rate + duration) / 2, (rate - duration) / 2


def learn_scale(scores, labels):
    common, difference = contrasts(scores)
    rate_y, duration_y = labels.T

    def derivative(gain):
        rate = rate_y * (common + gain * difference)
        duration = duration_y * (common - gain * difference)
        return np.mean(difference * (duration_y * expit(-duration) - rate_y * expit(-rate)))

    if derivative(0) >= 0:
        return 0.
    upper = 1.
    while derivative(upper) < 0:
        upper *= 2.
        if upper > 65536.:
            raise ValueError("Contrast calibration has no finite interior solution.")
    return brentq(derivative, 0., upper, xtol=1e-11)


def score_group(task):
    excluded, pair_ids = task
    result, n = DESIGN.train_predict(excluded, DESIGN.dual[pair_ids].ravel())
    return [(pair, result[:, i], n) for i, pair in enumerate(pair_ids)]


def init_worker(design):
    global DESIGN
    DESIGN = design


def collect_scores(design, workers):
    plans = defaultdict(set)
    for a, b in design.pairs:
        for inner, (x, y) in enumerate(design.pairs):
            if not {a, b} & {x, y}:
                plans[tuple(sorted([a, b, x, y]))].add(inner)
    jobs = [(key, sorted(ids)) for key, ids in sorted(plans.items())]
    print("Four-gene deletion fits:", len(jobs), flush=True)
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker, initargs=(design,)) as pool:
        output = pool.map(score_group, jobs, chunksize=8)
        inner_scores = {
            (genes, inner): (prediction, n)
            for (genes, _), group in zip(jobs, output)
            for inner, prediction, n in group
        }
    return inner_scores


def run(inputs, out, workers):
    global DESIGN
    DESIGN = HistoricalDesign(inputs)
    fits = collect_scores(DESIGN, workers)
    rows, pair_ids, labels = DESIGN.rows, DESIGN.dual, DESIGN.y[DESIGN.dual]
    held = rows.iloc[pair_ids[:, 0]][["a", "b"]].to_dict("records")
    pair_rows = []
    calibration_rows = []
    for outer, (a, b) in enumerate(DESIGN.pairs):
        base, train_count = DESIGN.train_predict((a, b), pair_ids[outer])
        eligible = [i for i, pair in enumerate(DESIGN.pairs) if not {a, b} & set(pair)]
        inner_predictions = [
            fits[tuple(sorted(chain((a, b), DESIGN.pairs[i]))), i] for i in eligible
        ]
        inner_scores = np.stack([pred for pred, _ in inner_predictions], axis=1)
        for i, model in enumerate(MODELS):
            gain = learn_scale(inner_scores[i], labels[eligible])
            current = base[i, 0]
            common, contrast = contrasts(current)
            corrected = np.array([common + gain * contrast, common - gain * contrast])
            actual = labels[outer]
            native_correct = (actual * current > TOL).all()
            corrected_correct = (actual * corrected > TOL).all()
            switch = actual[0] != actual[1]
            pair_rows.append(dict(
                **held[outer], model=model, train_rows=train_count, inner_pairs=len(eligible),
                gain=gain, true_rate=actual[0], true_duration=actual[1], true_switch=switch,
                rate_base=current[0], duration_base=current[1],
                rate_scaled=corrected[0], duration_scaled=corrected[1],
                base_both_correct=native_correct, scaled_both_correct=corrected_correct,
                change=int(corrected_correct)-int(native_correct),
            ))
            for j, inner in enumerate(eligible):
                calibration_rows.append(dict(
                    **held[outer], model=model, inner_a=held[inner]["a"], inner_b=held[inner]["b"],
                    train_rows=inner_predictions[j][1],
                    rate_score=inner_scores[i,j,0], duration_score=inner_scores[i,j,1],
                    true_rate=labels[inner,0], true_duration=labels[inner,1],
                ))
    pairs = pd.DataFrame(pair_rows)
    old = pd.read_csv(inputs / "legacy_reference.csv", float_precision="round_trip")
    check = pairs.merge(old, on=["a","b","model"], validate="one_to_one")
    assert len(check) == len(pairs) == 288
    deviation = np.max(np.abs(
        check[["rate_base","duration_base"]].to_numpy() - check[["rate_score","duration_score"]].to_numpy()))
    assert deviation < 1e-11, deviation
    legend = pd.read_csv(inputs / "phenotypes.csv", usecols=["a","b","a_name","b_name"])
    pairs = pairs.merge(legend, on=["a","b"], validate="many_to_one")
    results = []
    for model, source in pairs.groupby("model", sort=True):
        for group, frame in [("all", source), ("switch", source[source.true_switch]), ("stable", source[~source.true_switch])]:
            y = frame[["true_rate","true_duration"]].to_numpy()
            base = frame[["rate_base","duration_base"]].to_numpy()
            scaled = frame[["rate_scaled","duration_scaled"]].to_numpy()
            results.append(dict(model=model,group=group,n=len(frame),
                base_both=frame.base_both_correct.sum(),scaled_both=frame.scaled_both_correct.sum(),
                fixes=(frame.change>0).sum(),harms=(frame.change<0).sum(),
                base_switch=(base[:,0]*base[:,1]<0).sum(),scaled_switch=(scaled[:,0]*scaled[:,1]<0).sum(),
                base_nll=np.logaddexp(0, -y*base).mean(), scaled_nll=np.logaddexp(0, -y*scaled).mean(),
                median_gain=frame.gain.median(),min_gain=frame.gain.min(),max_gain=frame.gain.max(),
            ))
    out.mkdir(exist_ok=True, parents=True)
    pairs.to_csv(out / "pairs.csv", index=False, float_format="%.17g")
    pd.DataFrame(calibration_rows).to_csv(out / "calibration.csv.gz", index=False, float_format="%.17g",
        compression={"method":"gzip", "mtime":0})
    summary = pd.DataFrame(results)
    summary.to_csv(out / "summary.csv", index=False, float_format="%.17g")
    print(summary.to_string(index=False), flush=True)
    print("Historical maximum absolute deviation:", deviation, flush=True)
    print("Repairs and losses:\n", pairs.loc[pairs.change!=0,["model","a_name","b_name","change"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    run(args.inputs, args.out, args.workers)
