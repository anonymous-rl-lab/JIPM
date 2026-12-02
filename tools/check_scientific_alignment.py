"""Audit the Fong, Hsp12 and niraparib protocols described in manuscript v52.

Run from an extracted checkout with the release's numerical dependencies.
Fit the native Fong training design in a temporary directory. Read the
released Hsp12 pair calls and the original PARPi nominations/candidate pools.
"""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def module(name, path):
    spec = spec_from_file_location(name, path)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def fong(work):
    root = ROOT / "base/trio/fong"
    runner = module("fong_input", root / "run.py")
    sys.path.insert(0, str(root / "model"))
    try:
        trainer = module("fong_native_training", root / "model/freeze.py")
    finally:
        sys.path.pop(0)
    signatures = json.loads((root / "reference/reference.json").read_text())
    for name in ("early.csv.gz", "folds.csv", "late_train.csv.gz"):
        runner.expand(name, work, signatures)
    checks = []

    # Capture the actual three displacement designs used by the native fitter.
    # The smaller single-parent lookup fits also use Ridge and are left intact.
    native_ridge = trainer.Ridge

    class CheckedRidge(native_ridge):
        def fit(self, design, responses, **kwargs):
            super().fit(design, responses, **kwargs)
            if self.alpha == 5:
                require(responses.shape == (4547, 2), "Unexpected displacement training target")
                independent = [native_ridge(**self.get_params()).fit(design, responses[:, i])
                               for i in range(responses.shape[1])]
                gap = max(float(np.max(np.abs(self.coef_[i] - fit.coef_)))
                          for i, fit in enumerate(independent))
                intercept_gap = max(abs(float(self.intercept_[i] - fit.intercept_))
                                    for i, fit in enumerate(independent))
                fitted = self.predict(design)
                original_loss = np.square(responses - fitted).sum(axis=0) + self.alpha * np.square(self.coef_).sum(axis=1)
                separable_loss = np.array([np.square(responses[:, i] - model.predict(design)).sum()
                                           + self.alpha * np.square(model.coef_).sum()
                                           for i, model in enumerate(independent)])
                np.testing.assert_allclose(original_loss, separable_loss, rtol=self.tol, atol=0)
                # Retain the two-column layout and perturb only the other response.
                # With fixed design, each fitted output must be invariant to that change.
                other_response_gaps = []
                for i in range(2):
                    altered = np.array(responses, order="K", copy=True)
                    altered[:, 1-i] *= -1
                    counterfactual = native_ridge(**self.get_params()).fit(design, altered)
                    other_response_gaps.append(float(np.max(np.abs(counterfactual.coef_[i] - self.coef_[i]))))
                    np.testing.assert_allclose(counterfactual.coef_[i], self.coef_[i], rtol=0, atol=1e-12)
                    np.testing.assert_allclose(counterfactual.intercept_[i], self.intercept_[i], rtol=0, atol=1e-12)
                checks.append({"design_shape": list(design.shape), "separate_fit_max_coefficient_gap": gap,
                               "separate_fit_max_intercept_gap": intercept_gap, "native_lsqr_tolerance":self.tol,
                               "max_relative_objective_gap": float(np.max(np.abs(separable_loss/original_loss-1))),
                               "other_response_changed_max_coefficient_gap": max(other_response_gaps)})
            return self

    with patch.object(trainer, "Ridge", CheckedRidge):
        trainer.fit_early(work, work / "fit")
    require(len(checks) == 3, "Expected one cross-culture mean and two culture deviations")
    with np.load(work / "fit/coefficients.npz") as refit, np.load(root / "model/coefficients.npz") as frozen:
        for name in frozen.files:
            np.testing.assert_allclose(refit[name], frozen[name], atol=1e-10, rtol=0)

    pairs = pd.read_csv(ROOT / "paper/data/applications/Fong_pair_ledger.csv.gz")
    strict = pairs.loc[pairs.stratum.eq("switch")].set_index(["gene_a", "gene_b"])
    require(strict.index.is_unique and len(strict) == 326, "Strict-switch population")
    n_primary = int(strict.JIPM_strict_hit.sum())
    require(n_primary == 164, "Fong primary strict hits")
    changes = pd.read_csv(root / "reference/switch_changes.csv")
    comparisons = {}
    for method, expected in {"tm_legacy_simple": (133, 48, 17),
                             "tm_legacy_add": (131, 45, 12),
                             "end_all_best": (164, 13, 13)}.items():
        block = changes.loc[changes.reference.eq(method)].set_index(["gene_a", "gene_b"])
        require(block.index.is_unique and block.index.isin(strict.index).all(), "Fong change identities")
        directions = {}
        for label, column in [("JIPM", "candidate"), ("comparison", "reference")]:
            good = np.ones(len(block), dtype=bool)
            for culture in (1, 2):
                for cell in (1, 2):
                    key = f"target{culture}_end{cell}"
                    good &= block[key+"_"+column].eq(block[key+"_true"]).to_numpy()
            directions[label] = good
        np.testing.assert_array_equal(directions["JIPM"], strict.loc[block.index].JIPM_strict_hit)
        gain = int((directions["JIPM"] & ~directions["comparison"]).sum())
        loss = int((directions["comparison"] & ~directions["JIPM"]).sum())
        n_comparison = n_primary - gain + loss
        require((n_comparison, gain, loss) == expected and len(block) == gain + loss,
                f"Fong four-assignment outcome for {method}")
        comparisons[method] = {"comparison_hits": n_comparison, "JIPM_only": gain, "comparison_only": loss}
    return {"training_pairs_per_design": 4547, "separate_cell_line_ridge_refits": checks,
            "strict_switch_pairs": len(strict), "JIPM_hits": n_primary, "controls": comparisons}


def pair_keys(data):
    keys = pd.MultiIndex.from_frame(data[["a","b"]])
    require(keys.is_unique, "Repeated Hsp12 pair")
    return keys


def hsp12():
    root = ROOT / "base/experiments/frozen_five/E5/reference"
    header = pd.read_csv(root / "transfer/sealed92.csv")
    static = pd.read_csv(root / "native/hsp144_static_pair_calls.csv.gz")
    parent = pair_keys(static)
    subset = pair_keys(header)
    counts = header.groupby(["partition","seen_parents"]).size().to_dict()
    require(counts == {("bridge", 1):56, ("revisit", 0):36}, "Static training exclusions")
    require(len(parent) == 144 and subset.isin(parent).all(), "Static subsets outside the parent panel")
    native36 = pd.read_csv(root / "native/hsp36_pairs.csv.gz")
    native92 = pd.read_csv(root / "native/hsp56_pairs_and_36_revisit.csv.gz")
    require(set(pair_keys(native36)) == set(pair_keys(header.loc[header.seen_parents.eq(0)])),
            "36-pair static set differs from the original panel")
    require(set(pair_keys(native92)) == set(subset), "Static pair identities differ between ledgers")
    require(((np.sign(static.baseline_rate) == static.true_rate)
             & (np.sign(static.baseline_duration) == static.true_duration)).sum() == 99,
            "Static two-endpoint outcome")
    decoders = pd.read_csv(root / "native/hsp144_measured_decoder_calls.csv.gz")
    observed = {}
    for name, expected in {"J":(113,21), "A":(111,20)}.items():
        block = decoders.loc[decoders.model.eq(name) & decoders.decoder.eq("absolute_margin")]
        require(set(pair_keys(block)) == set(parent), "Trajectory decoding panel changed")
        correct = block.rate_pred.eq(block.rate_y) & block.duration_pred.eq(block.duration_y)
        switch = block.rate_y.ne(block.duration_y)
        budget = int(block.rate_pred.ne(block.duration_pred).sum())
        numbers = (int(correct.sum()), int((correct & switch).sum()))
        require(numbers == expected and int(switch.sum()) == 42 and budget == 29,
                "Fixed-budget measured-trajectory comparison")
        observed[name] = {"both_correct":numbers[0],"true_switches_correct":numbers[1],"switch_budget":budget}
    return {"original_pairs":len(parent), "exclusive_static_subsets":{"both_parents_held_out":36,
            "one_parent_held_out":56}, "original_panel_static_baseline_hits":99,
            "observed_trajectory_absolute_margin":observed}


def parpi():
    module_path = ROOT / "paper/scripts/rebuild_fixed_choices.py"
    scorer = module("paper_fixed_choice_scorer", module_path)
    slots, candidates, truths = scorer.read_sources()
    decisions, _ = scorer.evaluate(slots, candidates, truths)
    key = ["source_year", "target_year", "method", "anchor_id"]
    sizes = decisions.groupby(key).agg(evaluations=("evaluation_year", "nunique"),
                                       nominees=("partner_id", "nunique"), pool_sizes=("pool_size","nunique"))
    require(sizes.eq([2,1,1]).all().all(), "Nominee or pool changed across scoring batches")
    require(len(sizes) == 291 * 2 * 4, "Incomplete fixed-nomination universe")
    membership = candidates.set_index(["anchor_id", "partner_id"]).index
    require(membership.is_unique and len(membership) == 12458, "Common pool membership")
    nominated = pd.MultiIndex.from_frame(decisions[["anchor_id", "partner_id"]])
    require(nominated.isin(membership).all(), "Nomination outside the common pool")
    for batch, targets in truths.items():
        covered = candidates.merge(targets, on="pair_id", validate="many_to_one")
        require(len(covered) == len(candidates) and covered[["rho1","rho2"]].notna().all().all(),
                f"Incomplete scoring batch {batch}")
    hit = np.ones(len(decisions),dtype=bool)
    for rep in (1, 2):
        hit &= ((decisions[f"rho{rep}"] < 0) &
                (decisions[f"rank{rep}"] <= np.ceil(decisions.pool_size / 10))).to_numpy()
    np.testing.assert_array_equal(hit, decisions.hit_both)
    totals = decisions.loc[decisions.evaluation_role.eq("target")].groupby(["method","source_year"]).hit_both.sum()
    endpoints = {name:[int(totals[name,year]) for year in (2022,2023)]
                 for name in ["equal","functional_disagree"]}
    require(endpoints == {"equal":[279,264],"functional_disagree":[277,263]}, "Cross-batch target totals")
    indexed = decisions.pivot(index=["source_year","anchor_id","evaluation_role"], columns="method",
                              values="hit_both").astype(int)
    deltas = (indexed["functional_disagree"]-indexed["equal"]).unstack("evaluation_role")
    shifted = deltas.loc[deltas.source.eq(1)].target.value_counts().to_dict()
    require(shifted == {0:3,-1:1}, "Four source-batch gains rescore incorrectly")
    return {"anchors_per_direction":291,"common_anchor_partner_records":len(candidates),
            "fixed_anchor_method_direction_comparisons":len(sizes),"target_dual_repeat_hits":endpoints,
            "source_batch_gains_rescored":{"target_ties":3,"target_losses":1}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="optional JSON receipt")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="jipm-scientific-alignment-") as directory:
        results = {"paper_version":52, "Fong":fong(Path(directory)), "Hsp12":hsp12(), "PARPi":parpi(),
                   "status":"PASS"}
    payload = json.dumps(results, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(payload)
    print(payload, end="")


if __name__ == "__main__":
    main()
