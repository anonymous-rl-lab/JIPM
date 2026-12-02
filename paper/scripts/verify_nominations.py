"""Independently score frozen nominations, opportunities, paired decisions and anchor weights."""
import argparse
import hashlib
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/nominations"
STUDY = ROOT.parent / "studies/parpi_supplement"
EXPECTED = STUDY / "recent/full/expected"
sys.path.insert(0, str(STUDY))
from data_files import frozen_gzip

def source_path(name):
    if name == "all_scored_slots.csv.gz":
        return EXPECTED / "all_scored_slots.csv.xz"
    reference = DATA / name
    return reference if reference.exists() else EXPECTED / name

KEY = ["scope", "source_year", "input_rep", "anchor_id"]
REFS = ["equal", "single", "base"]
def digest(data):
    return hashlib.sha256(data).hexdigest()


def same(x, y):
    np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


def table(name):
    return pd.read_csv(source_path(name))


def endings(frame, prefix):
    """Apply the rank cut in the full eligible anchor pool, including each rho sign check."""
    hit = []
    exact = []
    for repeat in (1, 2):
        negative = frame[f"{prefix}rho{repeat}"].lt(0)
        rank = frame[f"{prefix}rank{repeat}"]
        hit.append(negative & rank.le((frame.pool_size + 9) // 10))
        exact.append(negative & rank.eq(1))
    def evaluate(pair):
        return np.where(frame.scope.eq("cross"), pair[0] & pair[1],
                        np.where(frame.input_rep.eq(1), pair[1], pair[0]))
    return evaluate(hit), evaluate(exact), hit


def check_nominees(ledger, candidates):
    same([len(ledger), len(candidates)], [14048, 6287])
    same(ledger.duplicated(["method", *KEY]).sum(), 0)
    same(candidates.duplicated([*KEY, "partner_id"]).sum(), 0)
    same((candidates.full_rank.le(3) | candidates.single_rank.le(3)).all(), True)
    for label in [*REFS, "selected"]:
        hit, exact, _ = endings(ledger, label + "_")
        same(hit, ledger[label + "_hit"])
        same(exact, ledger[label + "_exact"])
    hit, exact, _ = endings(candidates, "")
    same(hit, candidates.hit)
    same(exact, candidates.exact)
    available = candidates.groupby(KEY).agg(shortlist_hit=("hit", "max"), shortlist_exact=("exact", "max"))
    for method, g in ledger.groupby("method"):
        target = g.set_index(KEY).sort_index()
        pd.testing.assert_frame_equal(target[available.columns], available)
        choice = candidates.loc[candidates["selected__" + method]].set_index(KEY).sort_index()
        for field in ("partner_id", "rank1", "rank2", "rho1", "rho2"):
            same(choice[field], target["selected_" + field])
        if method.endswith("_disagree"):
            agree = target.equal_partner_id.eq(target.base_partner_id)
            same(target.loc[agree, "equal_partner_id"], target.loc[agree, "selected_partner_id"])


def check_paired(ledger):
    observed = table("paired_summary.csv").set_index(["method", "scope", "reference", "task"])
    for (method, scope), group in ledger.groupby(["method", "scope"]):
        tasks = [(f"{y}_R{r}", g) for (y, r), g in group.groupby(["source_year", "input_rep"])]
        for task, rows in [*tasks, ("all_slots", group)]:
            for ref in REFS:
                expected = observed.loc[(method, scope, ref, task)]
                same([len(rows), sum(rows.selected_partner_id != rows[ref + "_partner_id"])],
                     expected[["n", "changed"]])
                for ep in ["hit", "exact"]:
                    a, b = rows["selected_" + ep], rows[ref + "_" + ep]
                    delta = a.astype(int) - b.astype(int)
                    counts = [a.sum(), b.sum(), (delta == 1).sum(), (delta == -1).sum(), delta.sum()]
                    same(counts, expected[[ep + "_" + k for k in ("selected", "reference", "gains", "losses", "net")]])
    return len(observed)


def check_opportunities(ledger):
    allrows = ledger.loc[ledger.scope.eq("within")].copy()
    allrows["available"] = allrows.shortlist_exact & ~allrows.base_exact
    allrows["either_missed"] = allrows.available & ~allrows.equal_exact
    same(allrows.available, allrows.original_188)
    same(allrows.either_missed, allrows.original_153)
    totals = table("within_188_summary.csv").set_index(["method", "task"])
    splits = table("within_disagreement_opportunities.csv").set_index(["method", "reference_choices"])
    for method, group in allrows.groupby("method"):
        for split, g in group.groupby(group.equal_partner_id.eq(group.base_partner_id)):
            ref = "E_equals_B" if split else "E_differs_B"
            for flag, name in [("available", "188"), ("either_missed", "153")]:
                same([g[flag].sum(), (g[flag] & g.selected_exact).sum()],
                     splits.loc[(method, ref), ["opportunities_" + name, "repairs_" + name]])
        for task, g in [("all_slots", group)] + [
            (f"{y}_R{r}", a) for (y, r), a in group.groupby(["source_year", "input_rep"])
        ]:
            expected = totals.loc[(method, task)]
            hit = g.selected_exact
            for name, actual in {"selected_exact": hit.sum(), "base_exact": g.base_exact.sum(),
                                 "repaired_188": (g.available & hit).sum(),
                                 "repaired_153": (g.either_missed & hit).sum(),
                                 "original_908_lost": (g.base_exact & ~hit).sum(),
                                 "shortlist_exact": g.shortlist_exact.sum()}.items():
                same(actual, expected[name])
    return len(totals), len(splits)


def check_agreement_recoveries(ledger):
    """Recreate the panel 6e subset from the identities, full-pool ranks and measured rho."""
    by_method = {}
    for name in ("functional", "functional_disagree"):
        within = ledger.loc[ledger.scope.eq("within") & ledger.method.eq(name)]
        same_choice = within.equal_partner_id.eq(within.base_partner_id)
        equal_first = endings(within, "equal_")[1]
        paired_first = endings(within, "base_")[1]
        selected_first = endings(within, "selected_")[1]
        slots = within.shortlist_exact & ~equal_first & ~paired_first & same_choice
        by_method[name] = within.loc[slots].set_index(KEY).index.sort_values()
        same(slots.sum(), 133)
        same((slots & selected_first).sum(), 31 if name == "functional" else 0)
    pd.testing.assert_index_equal(by_method["functional"], by_method["functional_disagree"])
    return {"shortlisted_first_and_same_incorrect_nominee": 133, "full_shortlist_diagnostic_recovered": 31,
            "restricted_recovered": 0}


def check_bounds(candidates):
    cross = candidates.loc[candidates.scope.eq("cross")]
    expected = table("constraint_ceiling_summary.csv").set_index(["source_year", "search_space"])
    for y, g in cross.groupby("source_year"):
        eq = g.partner_id.eq(g.equal_partner_id)
        legal = eq | g.equal_partner_id.ne(g.base_partner_id)
        proposed = eq | g[[c for c in g if c.startswith("selected__") and c.endswith("_disagree")]].any(axis=1)
        baseline = g.loc[eq, "hit"].sum()
        for name, eligible in {"full_shortlist": np.ones(len(g), bool), "eligible_shortlist": legal,
                               "guarded_proposals": proposed}.items():
            possible = g.loc[eligible & g.hit, "anchor_id"].nunique()
            same([baseline, possible, possible - baseline],
                 expected.loc[(y, name), ["original_equal", "perfect_selection_hits", "largest_possible_gain"]])
    return len(expected)


def check_intervals(ledger):
    source = table("anchor_sensitivity.csv").set_index(["method", "scope", "reference", "metric", "task"])
    count = 0
    for (method, scope), g in ledger.groupby(["method", "scope"]):
        for ref in REFS:
            for ep, scale in (("hit", 100), ("exact", 100), ("rho", 1)):
                suffix = "scoring_rho" if ep == "rho" else ep
                delta = g["selected_" + suffix].astype(float) - g[ref + "_" + suffix].astype(float)
                mat = g.assign(delta=delta).pivot(index="anchor", columns=["source_year", "input_rep"], values="delta").sort_index()
                # The same anchor has the same weight across the two years and input repeats.
                weights = np.random.default_rng(284018).exponential(size=(10000, len(mat)))
                draws = scale * (weights @ mat.fillna(0).to_numpy()) / (weights @ mat.notna().to_numpy(float))
                means = scale * mat.mean(axis=0).to_numpy()
                views = [f"{y}_R{r}" for y, r in mat.columns]
                for key, est, sample in zip(views + ["equal_task_mean"], [*means, means.mean()],
                                            [*draws.T, draws.mean(axis=1)]):
                    np.testing.assert_allclose([est, *np.quantile(sample, [.025, .975])],
                        source.loc[(method, scope, ref, ep, key), ["estimate", "low", "high"]],
                        rtol=1e-10, atol=1e-10)
                    count += 1
    same(count, len(source))
    return count


def replicate_diagnostics(ledger):
    records = []
    for method in ("functional_disagree", "functional"):
        cross = ledger.loc[(ledger.scope == "cross") & (ledger.method == method)]
        for source_year, g in cross.groupby("source_year"):
            for ref in ("equal", "base", "single"):
                for readout, suffix in (("target_R1", "hit1"), ("target_R2", "hit2"), ("both_target_repeats", "hit")):
                    a, b = g["selected_" + suffix], g[ref + "_" + suffix]
                    records.append([method, source_year, 4045-source_year, ref, readout, len(g), int(a.sum()),
                                    int(b.sum()), int((a & ~b).sum()), int((b & ~a).sum()), int(a.sum()-b.sum())])
    return pd.DataFrame(records, columns=["method","source_year","target_year","reference","strong_readout","slots",
                                          "selected","reference_hits","gains","losses","net"])


def write_json(path, data):
    path.write_text(json.dumps(data,indent=2,sort_keys=True)+"\n",encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    opt=parser.parse_args()
    hashes=json.loads((DATA/"source_hashes.json").read_text())
    for name, expected in hashes.items():
        payload = frozen_gzip(name) if name == "all_scored_slots.csv.gz" else source_path(name).read_bytes()
        same(digest(payload),expected)
    ledger, candidates=table("all_scored_slots.csv.gz"),table("shortlist_candidate_evidence.csv.gz")
    check_nominees(ledger,candidates)
    with threadpool_limits(1):
        intervals=check_intervals(ledger)
    counts=check_paired(ledger)
    opportunities,splits=check_opportunities(ledger)
    shared_errors=check_agreement_recoveries(ledger)
    ceiling=check_bounds(candidates)
    diag=replicate_diagnostics(ledger)
    pd.testing.assert_frame_equal(diag,pd.read_csv(DATA/"target_replicate_decomposition.csv"))
    write_json(opt.out,dict(status="passed",sealed_scored_slot_rows=len(ledger),shortlisted_candidate_rows=len(candidates),
        shared_error_diagnostic=shared_errors,paired_summary_rows_checked=counts,
        opportunity_rows_checked=opportunities,opportunity_split_rows_checked=splits,
        oracle_bounds_checked=ceiling,anchor_weight_sensitivity_rows_checked=intervals,anchor_reweightings=10000,
        per_target_replicate_comparisons=len(diag),result_hashes=hashes))
    print("Validated sealed decisions, paired comparisons, opportunity ceilings and fixed-anchor ranges.")

if __name__=="__main__":
    main()
