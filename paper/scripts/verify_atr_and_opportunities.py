"""Check the two ATR contrasts and Fig. 6c from archived measurements and decisions."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from v52_sources import ROOT, byte_source_paths

SOURCES = byte_source_paths()
ATR = SOURCES[Path("SourceData/ATR_v47/data/atr_summary.csv")]
SIGNALS = SOURCES[Path("SourceData/Diagnostics/sealed_inputs.npz")]
NOMINATIONS = ROOT / "studies/parpi_supplement/recent/full/expected/all_scored_slots.csv.xz"
CANDIDATES = SOURCES[Path("SourceData/Audit/PARPi_v48/shortlist_candidate_evidence.csv.gz")]
KEY = ["source_year", "input_rep", "anchor_id"]


def atr_contrasts():
    summary = pd.read_csv(ATR).query("candidate == 'PaD' and baseline == 'additive'").set_index("input_rep")
    records = {}
    with np.load(SIGNALS) as data:
        mask = data["study_labels"][data["study"]] == "ATR"
        for rep in [1, 2]:
            row = summary.loc[rep]
            take = mask & (data["input_rep"] == rep)
            pair, occurrences = np.unique(data["pair_id"][take], return_counts=True)
            assert len(pair) == row.n_pairs == 15750 and (occurrences == 2).all()
            y = data["observed"][take]
            losses = [float(np.mean((y - data[k][take]) ** 2)) for k in ["pred_sync", "pred_ind"]]
            for key, fitted, reference, expected in [
                ("joint_vs_source_addition", row.candidate_mse, row.baseline_mse, (11.03, 12.93)),
                ("synchronous_vs_separate_parent_exchange", *losses, (4.40, 3.08)),
            ]:
                reduction = 100 * (reference - fitted) / reference
                assert round(reduction, 2) == expected[rep - 1]
                records[f"{key}_{rep}_to_{3-rep}"] = dict(pairs=len(pair), fitted_mse=fitted,
                                                            reference_mse=reference, percent=reduction)
    return records


def first(rows, prefix=""):
    r1 = (rows[prefix+"rank1"] == 1) & (rows[prefix+"rho1"] < 0)
    r2 = (rows[prefix+"rank2"] == 1) & (rows[prefix+"rho2"] < 0)
    return r1.where(rows.input_rep.eq(2), r2)


def nominations():
    ledger = pd.read_csv(NOMINATIONS).query("scope == 'within' and method == 'functional'").set_index(KEY, drop=False)
    candidates = pd.read_csv(CANDIDATES).query("scope == 'within'").copy()
    assert ledger.index.is_unique and len(ledger) == 1174
    assert not candidates.duplicated(KEY+["partner_id"]).any()
    assert (candidates.full_rank.le(3) | candidates.single_rank.le(3)).all()
    possible = candidates.assign(first=first(candidates)).groupby(KEY)["first"].any().reindex(ledger.index)
    assert possible.notna().all()
    base, equal, full = [first(ledger, k + "_") for k in ["base", "equal", "selected"]]
    agreement = ledger.base_partner_id.eq(ledger.equal_partner_id)
    missed = possible & ~base & ~equal
    shared_error = missed & agreement
    expected = [1174, 908, 934, 188, 153, 133, 34, 31]
    actual = [len(ledger), base.sum(), full.sum(), (possible & ~base).sum(), missed.sum(),
              shared_error.sum(), (missed & full).sum(), (shared_error & full).sum()]
    np.testing.assert_array_equal(actual, expected)
    fields = ["slots", "original_paired_first", "unrestricted_first", "paired_miss_first_available",
              "both_miss_first_available", "same_wrong_nominee_first_available",
              "unrestricted_repairs_among_both_misses", "unrestricted_repairs_among_agreed_misses"]
    return dict(zip(fields, map(int, actual))), ledger


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    atr = atr_contrasts()
    counts, ledger = nominations()
    receipt = dict(status="passed", atr=atr, parpi_diagnostic=counts,
                   paper_inputs=[str(path.relative_to(ROOT)) for path in (ATR, SIGNALS, NOMINATIONS, CANDIDATES)])
    args.out.write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf-8")
    print("Verified the four ATR percentages against their distinct reference models and 31 recoveries among 133 slots.")
