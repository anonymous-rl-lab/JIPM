"""Probe one-coefficient calibration with a paired loss and a count objective."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit


def minimum_margin_line(frame):
    rate, duration = frame[["rate_score", "duration_score"]].to_numpy().T
    rate_y, duration_y = frame[["true_rate", "true_duration"]].to_numpy().T
    common, difference = (rate + duration) / 2, (rate - duration) / 2
    switch = rate_y != duration_y
    intercept = np.where(switch, -abs(common), rate_y * common)
    slope = np.where(switch, rate_y * difference, -abs(difference))
    return intercept, slope


def learn_worst_margin_gain(intercept, slope):
    def derivative(gain):
        return -np.mean(slope * expit(-intercept - gain * slope))

    if derivative(0.) >= 0:
        return 0.
    upper = 1.
    while derivative(upper) < 0:
        upper *= 2.
        if upper > 65536.:
            raise ValueError("Paired loss has no finite interior solution.")
    return brentq(derivative, 0., upper, xtol=1e-11)


def count_gains(intercept, slope):
    nonzero = slope != 0
    crossing = -intercept[nonzero] / slope[nonzero]
    positive_breaks = np.unique(crossing[crossing > 0])
    left = np.r_[0., positive_breaks]
    middle = (left[:-1] + left[1:]) / 2
    gains = np.r_[0., 1., middle, left[-1] + 1.]
    margins = intercept[:, None] + slope[:, None] * gains
    return gains, margins > 0


def learn_pair_count_gain(intercept, slope):
    gains, correct = count_gains(intercept, slope)
    counts = correct.sum(axis=0)
    ties = np.flatnonzero(counts == max(counts))
    # Close-to-one tie-break is fixed before reading outer test outcomes.
    return gains[ties[np.argmin(abs(gains[ties] - 1.))]]


def run(results):
    calibration = pd.read_csv(results / "calibration.csv.gz")
    rows = pd.read_csv(results / "pairs.csv").set_index(["a", "b", "model"])
    decisions = []
    for key, frame in calibration.groupby(["a", "b", "model"]):
        fit_c, fit_d = minimum_margin_line(frame)
        pair = rows.loc[key]
        y = pair[["true_rate", "true_duration"]].to_numpy(dtype=float)
        rate, duration = pair[["rate_base", "duration_base"]].to_numpy(dtype=float)
        common, contrast = (rate + duration) / 2, (rate - duration) / 2
        for name, learn in (("worst_end", learn_worst_margin_gain), ("pair_count", learn_pair_count_gain)):
            gain = learn(fit_c, fit_d)
            margins = np.array([common + gain * contrast, common - gain * contrast])
            correct = bool((y * margins > 1e-12).all())
            decisions.append(dict(a=key[0],b=key[1],model=key[2], objective=name,
                a_name=pair.a_name, b_name=pair.b_name, true_switch=pair.true_switch,
                gain=gain, rate_score=margins[0], duration_score=margins[1],
                rate_baseline=rate, duration_baseline=duration,
                both_correct=correct, base_both_correct=pair.base_both_correct,
                change=int(correct)-int(pair.base_both_correct),
                nll=np.logaddexp(0., -y*margins).mean()))
    scores = pd.DataFrame(decisions)
    scores.to_csv(results / "paired_objective_pairs.csv", index=False, float_format="%.17g")
    summary = []
    for (model, objective), source in scores.groupby(["model", "objective"]):
        for group, frame in [("all",source), ("switch",source[source.true_switch]), ("stable",source[~source.true_switch])]:
            summary.append(dict(model=model,objective=objective,group=group,n=len(frame),
                both_correct=frame.both_correct.sum(),base_both=frame.base_both_correct.sum(),
                fixes=(frame.change>0).sum(),harms=(frame.change<0).sum(),
                median_gain=frame.gain.median(),min_gain=frame.gain.min(),max_gain=frame.gain.max(),
                nll=frame.nll.mean()))
    report = pd.DataFrame(summary)
    report.to_csv(results / "paired_objective_summary.csv", index=False, float_format="%.17g")
    print(report.to_string(index=False))
    print(scores.loc[scores.change!=0,["model","objective","a_name","b_name","true_switch","change"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parent / "results")
    run(parser.parse_args().results)
