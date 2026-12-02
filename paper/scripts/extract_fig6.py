"""Extract and cross-check source counts for Fig. 6 from frozen decisions."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1] / "studies/parpi_supplement"
MODELS = ["partner_single", "equal_rank", "original_pair", "listwise_disagree",
          "functional_disagree", "functional"]


def extract():
    expected = STUDY / "recent/full/expected"
    ledger = pd.read_csv(expected / "all_scored_slots.csv.xz")
    summary = pd.read_csv(STUDY / "results/nomination_summary.csv").set_index("method")
    ceiling = pd.read_csv(expected / "constraint_ceiling_summary.csv")
    preference = {"partner_single": "single", "equal_rank": "equal", "original_pair": "base"}
    records = []
    for method in MODELS:
        column = preference.get(method, "selected")
        model_name = "listwise_disagree" if method in preference else method
        rows = ledger.loc[ledger.method.eq(model_name)].copy()
        if rows.duplicated(["scope", "source_year", "input_rep", "anchor_id"]).any():
            raise ValueError("Duplicate evaluation slot for " + method)
        by_year = {}
        within = rows.loc[rows.scope.eq("within")]
        def first(prefix):
            r1 = within[f"{prefix}_rho1"].lt(0) & within[f"{prefix}_rank1"].eq(1)
            r2 = within[f"{prefix}_rho2"].lt(0) & within[f"{prefix}_rank2"].eq(1)
            return np.where(within.input_rep.eq(1), r2, r1)
        selected, base = first(column), first("base")
        for year in [2022, 2023]:
            block = rows.loc[rows.source_year.eq(year) & rows.scope.eq("cross")]
            cut = (block.pool_size + 9) // 10
            both = (block[f"{column}_rho1"].lt(0) & block[f"{column}_rank1"].le(cut)
                    & block[f"{column}_rho2"].lt(0) & block[f"{column}_rank2"].le(cut))
            assert len(block) == 291
            by_year[f"cross_from_{year}"] = int(both.sum())
            by_year[f"within_{year}"] = int(selected[within.source_year.eq(year)].sum())
        assert len(within) == 1174
        record = dict(method=method, **by_year, within_total=int(selected.sum()),
                      gained=int((selected & ~base).sum()), lost=int((~selected & base).sum()))
        assert record["within_total"] == 908 + record["gained"] - record["lost"]
        original = summary.loc[method]
        assert (record["cross_from_2022"], record["cross_from_2023"], record["within_total"]) == (
            original.cross_2022_to_2023_strong_of_291, original.cross_2023_to_2022_strong_of_291,
            original.within_first_of_1174)
        records.append(record)
    bound = ceiling[ceiling.search_space.eq("eligible_shortlist")].sort_values("source_year")
    assert list(bound.source_year) == [2022, 2023] and list(bound.n) == [291, 291]
    return (pd.DataFrame(records),
            bound[["source_year", "target_year", "n", "original_equal", "perfect_selection_hits",
                   "largest_possible_gain"]])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    counts, bounds = extract()
    counts.to_csv(args.out / "fig6_counts.csv", index=False)
    bounds.to_csv(args.out / "fig6_ceiling.csv", index=False)
    for name in ("fig6_counts.csv", "fig6_ceiling.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(args.out/name), pd.read_csv(HERE.parent/"data/nominations"/name))
