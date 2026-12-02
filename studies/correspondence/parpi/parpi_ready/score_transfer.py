"""Score the sealed four-cell PARPi pure-kernel transfer comparison."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from parpi_inputs import BATCHES, KEY, digest, verify_gate


def score_group(weights, sync, ind, high):
    base = np.asarray(weights, dtype=float)
    stats = {}
    for name, mask in [("all", np.ones(len(high), bool)), ("high", high), ("low", ~high)]:
        mat = np.column_stack([mask, sync*mask, ind*mask])
        mass, sync_total, ind_total = (base @ mat).T
        if np.any(mass <= 0) or np.any(ind_total <= 0):
            raise ValueError("Degenerate gene-node weighting or errors; inspect design")
        stats[name+"_mse_sync"] = sync_total/mass
        stats[name+"_mse_ind"] = ind_total/mass
        stats[name+"_gain"] = (ind_total - sync_total)/mass
        stats[name+"_relative_gain_pct"] = 100*(1 - sync_total/ind_total)
    stats["high_minus_low"] = stats["high_gain"] - stats["low_gain"]
    return stats


def summarize(records):
    cells = list(records.groupby(["year", "rep"], sort=True))
    all_genes = np.unique(np.r_[records.hgnc_a, records.hgnc_b])
    n_genes = len(all_genes)
    generator = np.random.default_rng(20261130)
    draws = generator.multinomial(n_genes, np.full(n_genes, 1/n_genes), size=2000)
    summaries, extremes = [], []
    for (year, rep), rows in cells:
        a, b = np.searchsorted(all_genes, rows.hgnc_a), np.searchsorted(all_genes, rows.hgnc_b)
        sync, ind, high = rows.sync_se.to_numpy(), rows.ind_se.to_numpy(), rows.high.to_numpy(bool)
        point = score_group(np.ones((1, len(rows))),sync,ind,high)
        samples = {key: [] for key in point}
        for start in range(0,len(draws),32):
            current = draws[start:start+32]
            stats = score_group(current[:,a] * current[:,b],sync,ind,high)
            for key, val in stats.items():
                samples[key].append(val)
        entry = {"year": year,"input_rep": rep,"target_rep": 3-rep,"n": len(rows),
                 "high_n": int(high.sum()),"low_n": int((~high).sum()),
                 "coverage_ok": min(high.mean(),1-high.mean())>=.1,
                 "improved_pairs": int(rows.gain.gt(0).sum()),
                 "worsened_pairs": int(rows.gain.lt(0).sum()),"ties": int(rows.gain.eq(0).sum())}
        for key, val in point.items():
            entry[key] = float(val[0])
            entry[key+"_lo"], entry[key+"_hi"] = np.quantile(np.concatenate(samples[key]),[.025,.975])
        summaries.append(entry)
        for label, subset in [("improved",rows[rows.gain>0].nlargest(10,"gain")),
                              ("worsened",rows[rows.gain<0].nsmallest(10,"gain"))]:
            extremes.append(subset.assign(change=label))
    return pd.DataFrame(summaries), pd.concat(extremes, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ["gate","seal","targets","out"]:
        parser.add_argument("--"+option,required=True,type=Path)
    args=parser.parse_args()
    verify_gate(args.gate)
    seal=json.loads((args.seal/"prediction_seal.json").read_text())
    path=args.seal/"predictions.csv.gz"
    if digest(path)!=seal["sha256"] or digest(args.gate)!=seal["gate_sha256"] or seal["rows"]!=25488:
        raise ValueError("Prediction seal, gate, or expected row count changed")
    frame=pd.read_csv(path,float_precision="round_trip")
    if frame.duplicated(["year","rep","row_id"]).any() or frame.duplicated(["year","rep","pair_id"]).any():
        raise ValueError("Duplicate sealed forecast")
    scored, sources = [], {}
    for year in BATCHES:
        target_file=args.targets/str(year)/"scoring_targets"/"test_targets.csv"
        sources[str(year)]=digest(target_file)
        labels=pd.read_csv(target_file,usecols=KEY+["rep1_target","rep2_target"],float_precision="round_trip")
        primary=labels[labels.group.eq("primary_pair_test")]
        for rep in [1,2]:
            subset=frame[frame.year.eq(year) & frame.rep.eq(rep)].copy()
            joined=subset.merge(primary[KEY+[f"rep{3-rep}_target"]],on=KEY,how="outer",validate="one_to_one",indicator=True)
            if len(joined)!=len(subset) or not joined["_merge"].eq("both").all():
                raise ValueError("Forecast population differs from target population")
            joined=joined.drop(columns="_merge").rename(columns={f"rep{3-rep}_target":"observed"})
            if not np.isfinite(joined.observed).all():
                raise ValueError("Nonfinite evaluation target")
            joined["sync_se"]=(joined.pred_sync-joined.observed)**2
            joined["ind_se"]=(joined.pred_ind-joined.observed)**2
            joined["gain"]=joined.ind_se-joined.sync_se
            scored.append(joined)
    records=pd.concat(scored,ignore_index=True)
    with threadpool_limits(limits=1):
        summary,extremes=summarize(records)
    args.out.mkdir(parents=True,exist_ok=True)
    records.to_csv(args.out/"pair_ledger.csv.gz", index=False,compression={"method":"gzip","mtime":0})
    summary.to_csv(args.out/"summary.csv",index=False)
    extremes.to_csv(args.out/"top_changes.csv",index=False)
    report={"target_sha256":sources,"prediction_seal_sha256":digest(args.seal/"prediction_seal.json"),
            "gene_node_draws":2000,"rng_seed":20261130,"bootstrap_gene_universe":"union of primary HGNC nodes, same draws in all cells",
            "all_four_cells_pass":bool((summary.coverage_ok & summary.all_gain.gt(0) & summary.high_minus_low.gt(0)).all())}
    (args.out/"score_receipt.json").write_text(json.dumps(report,indent=2)+"\n")
    print(summary[["year","input_rep","n","high_n","low_n","all_mse_sync","all_mse_ind","all_relative_gain_pct","high_minus_low"]].to_string(index=False))


if __name__=="__main__":
    main()
