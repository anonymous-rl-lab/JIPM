"""Rescore fixed PARPi nominations against the same eligible candidates in either year."""
import argparse
import lzma
from pathlib import Path

import numpy as np
import pandas as pd


STUDY = Path(__file__).resolve().parents[2] / "studies/parpi_supplement"
EARLY = STUDY / "early/sources/top3/jipm_top3/inputs"
FINAL = STUDY / "recent/full/expected/all_scored_slots.csv.xz"
COLUMNS = ("functional_disagree", "equal", "base", "single")
OUTCOMES = ("hit1", "hit2", "hit_both", "hit_either", "first1", "first2", "first_both")


def read_sources():
    slots = pd.read_csv(FINAL, float_precision="round_trip")
    features, truths = [], {}
    for year in (2022, 2023):
        for kind in ("features", "truth"):
            source = EARLY / f"{kind}_{year}.csv.gz.xz"
            with lzma.open(source) as infile:
                data = pd.read_csv(infile, float_precision="round_trip")
            if kind == "truth":
                truths[year] = data[["pair_id", "rho1", "rho2"]]
            else:
                features.append(data[["batch", "input_rep", "anchor_id", "partner_id", "pair_id"]])
    feats = pd.concat(features)
    if feats.duplicated(["batch", "input_rep", "anchor_id", "partner_id"]).any():
        raise ValueError("Duplicate candidate entries in source panels.")
    pools = (feats.groupby(["anchor_id", "partner_id", "pair_id"]).size()
             .loc[lambda n: n == 4].reset_index().drop(columns=0))
    pools["pool_size"] = pools.groupby("anchor_id").partner_id.transform("size")
    pools = pools[pools.pool_size >= 10].copy()
    slots = slots[slots.method.eq("functional_disagree") & slots.scope.eq("cross")].copy()
    if pools.anchor_id.nunique() != 291 or len(slots) != 582:
        raise ValueError("Panel size differs from the fixed cross-year evaluation.")
    return slots, pools, truths


def measured_outcomes(pools, truth):
    m = pools.merge(truth, on="pair_id", validate="many_to_one").sort_values(["anchor_id", "partner_id"])
    assert len(m) == len(pools)
    for rep in [1, 2]:
        rho = f"rho{rep}"
        m[f"rank{rep}"] = m.groupby("anchor_id")[rho].rank(method="first").astype(int)
        m[f"hit{rep}"] = m[rho].lt(0) & m[f"rank{rep}"].le((m.pool_size + 9) // 10)
        m[f"first{rep}"] = m[rho].lt(0) & m[f"rank{rep}"].eq(1)
    m["hit_both"] = m.hit1 & m.hit2
    m["hit_either"] = m.hit1 | m.hit2
    m["first_both"] = m.first1 & m.first2
    return m


def evaluate(slots, pools, truths):
    rows, audits = [], []
    for eval_year, truth in truths.items():
        observed = measured_outcomes(pools, truth)
        for method in COLUMNS:
            prefix = "selected" if method == "functional_disagree" else method
            decisions = slots[["source_year", "target_year", "anchor_id", "anchor", "pool_size",
                               prefix + "_partner_id", prefix + "_partner"]].rename(columns={
                                   prefix + "_partner_id": "partner_id", prefix + "_partner": "partner"})
            calls = decisions.merge(observed, on=["anchor_id", "partner_id", "pool_size"], validate="many_to_one")
            assert len(calls) == len(decisions)
            calls["evaluation_year"] = eval_year
            calls["evaluation_role"] = np.where(calls.target_year.eq(eval_year), "target", "source")
            calls["method"] = method
            rows.append(calls)
            original = slots[slots.target_year.eq(eval_year)].set_index("anchor_id")
            replay = calls[calls.target_year.eq(eval_year)].set_index("anchor_id").reindex(original.index)
            for field, recorded in [("rank1", "rank1"), ("rank2", "rank2"), ("rho1", "rho1"),
                                    ("rho2", "rho2"), ("hit1", "hit1"), ("hit2", "hit2"),
                                    ("hit_both", "hit"), ("first_both", "exact")]:
                np.testing.assert_array_equal(replay[field], original[prefix + "_" + recorded])
                audits.append((eval_year, method, field))
    return pd.concat(rows, ignore_index=True), audits


def summarize(data, dest):
    unit = ["source_year", "target_year", "evaluation_year", "evaluation_role", "anchor_id", "anchor"]
    by = unit[:4]
    totals = data.groupby(by + ["method"], as_index=False)[list(OUTCOMES)].sum()
    totals.to_csv(dest / "fixed_nomination_counts.csv", index=False)
    treated = data[data.method.eq("functional_disagree")].copy()
    transitions = []
    ledgers = []
    for comparator in ["equal", "base", "single"]:
        old = data[data.method.eq(comparator)]
        cases = treated.merge(old, on=unit, suffixes=("_functional", "_reference"), validate="one_to_one")
        cases["choice_changed"] = cases.partner_id_functional.ne(cases.partner_id_reference)
        cases["comparator"] = comparator
        for field in OUTCOMES:
            diff = cases[f"{field}_functional"].astype(int) - cases[f"{field}_reference"].astype(int)
            cases[f"change_{field}"] = diff
            for values, frame in cases.groupby(by):
                d = frame[f"change_{field}"]
                transitions.append(dict(zip(by, values), comparator=comparator, outcome=field, n=len(frame),
                                        changed_choices=int(frame.choice_changed.sum()),
                                        gains=int(d.gt(0).sum()), losses=int(d.lt(0).sum()), net=int(d.sum())))
        ledgers.append(cases.loc[cases.choice_changed,
             unit + ["pool_size_functional", "comparator", "partner_reference", "partner_functional",
                     "rank1_reference", "rank2_reference", "rank1_functional", "rank2_functional",
                     "rho1_reference", "rho2_reference", "rho1_functional", "rho2_functional",
                     "hit1_reference", "hit2_reference", "hit1_functional", "hit2_functional",
                     "change_hit_both"]])
    pd.DataFrame(transitions).to_csv(dest / "fixed_nomination_transitions.csv", index=False)
    changes = pd.concat(ledgers).sort_values(["source_year", "comparator", "anchor_id", "evaluation_year"])
    changes.to_csv(dest / "fixed_changed_choices.csv", index=False)


def check_tables(folder):
    changes = pd.read_csv(folder / "fixed_changed_choices.csv")
    counts = pd.read_csv(folder / "fixed_nomination_counts.csv")
    transitions = pd.read_csv(folder / "fixed_nomination_transitions.csv")
    assert len(counts) == 16 and len(transitions) == 84
    key = ["source_year", "target_year", "comparator", "anchor_id"]
    a = changes[changes.evaluation_role.eq("source")].set_index(key).sort_index()
    b = changes[changes.evaluation_role.eq("target")].set_index(key).sort_index()
    for field in ("partner_reference", "partner_functional", "pool_size_functional"):
        pd.testing.assert_series_equal(a[field], b[field])
    assert not changes.duplicated(key + ["evaluation_role"]).any()
    for which in ("functional", "reference"):
        for rep in (1, 2):
            rho, rank = changes[f"rho{rep}_{which}"], changes[f"rank{rep}_{which}"]
            hit = rho.lt(0) & rank.le((changes.pool_size_functional + 9) // 10)
            np.testing.assert_array_equal(hit, changes[f"hit{rep}_{which}"])
            changes[f"first{rep}_{which}"] = rho.lt(0) & rank.eq(1)
        changes[f"hit_both_{which}"] = changes[f"hit1_{which}"] & changes[f"hit2_{which}"]
        changes[f"hit_either_{which}"] = changes[f"hit1_{which}"] | changes[f"hit2_{which}"]
        changes[f"first_both_{which}"] = changes[f"first1_{which}"] & changes[f"first2_{which}"]
    totals = counts.set_index(["source_year", "evaluation_year", "method"])
    rows = changes.groupby(["source_year", "evaluation_year", "comparator"])
    for stat in transitions.itertuples():
        subset = rows.get_group((stat.source_year, stat.evaluation_year, stat.comparator))
        values = (subset[stat.outcome + "_functional"].astype(int)
                  - subset[stat.outcome + "_reference"].astype(int))
        assert (len(subset), int(values.gt(0).sum()), int(values.lt(0).sum())) == (stat.changed_choices, stat.gains, stat.losses)
        test = totals.loc[(stat.source_year, stat.evaluation_year, "functional_disagree"), stat.outcome]
        ref = totals.loc[(stat.source_year, stat.evaluation_year, stat.comparator), stat.outcome]
        assert stat.n == 291 and test - ref == values.sum() == stat.net
    groups = changes[changes.comparator.eq("equal")].pivot(index=key, columns="evaluation_role", values="change_hit_both")
    source_gains = groups.loc[groups.source.eq(1), "target"].value_counts().to_dict()
    assert source_gains == {0: 3, -1: 1}
    print(f"Checked all {len(transitions)} replicate and paired contrasts, and the four source-year gains.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    scored, audits = evaluate(*read_sources())
    summarize(scored, args.out)
    check_tables(args.out)
    reference = Path(__file__).resolve().parents[1] / "data/nominations/transfer"
    for table in ("fixed_changed_choices.csv", "fixed_nomination_counts.csv", "fixed_nomination_transitions.csv"):
        if (reference / table).read_bytes() != (args.out / table).read_bytes():
            raise ValueError(f"Frozen decisions differ from the v52 manuscript source: {table}")
    print(f"Rebuilt all three transfer tables and verified {len(audits)} target-year series.")
