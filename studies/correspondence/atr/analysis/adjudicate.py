"""Apply the locally locked sign and group-coverage gates for ATR -> PARPi."""
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd

LOCK_SHA256="62621c6973e0e0cd03111236c9337dce91904cbc933cde7c18fea1bae7a72ca0"


def get_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--primary",type=Path,required=True)
    ap.add_argument("--fair",type=Path,required=True)
    ap.add_argument("--protocol",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    if get_sha(args.protocol)!=LOCK_SHA256:
        raise ValueError("Unknown protocol hash")
    axes=[]
    receipts=[]
    for kind,data in (("primary",args.primary),("equal_budget",args.fair)):
        receipt=json.loads((data/"scoring_receipt.json").read_text())
        receipts.append(receipt)
        if receipt["protocol_sha256"]!=LOCK_SHA256 or receipt["oof_assignments"]!=63000:
            raise ValueError(f"Unexpected scoring receipt: {kind}")
        eff=pd.read_csv(data/"effects.csv").query("scope=='all'")
        for r in eff.itertuples(index=False):
            axes.append(dict(comparison=kind,contrast="overall sync gain",input_rep=r.input_rep,target_rep=r.target_rep,
                             value=r.pct,unit="percent MSE reduction",low=r.pct_lo,high=r.pct_hi))
        if kind=="primary":
            mod=pd.read_csv(data/"moderator_contrast.csv")
            for r in mod.itertuples(index=False):
                axes.append(dict(comparison=kind,contrast="high-minus-low paired gain",
                                input_rep=r.input_rep,target_rep=r.target_rep,value=r.high_minus_low,unit="squared-response units",
                                low=r.high_minus_low_lo,high=r.high_minus_low_hi))
    for key in ("targets_sha256","moderator_sha256","target_sha256","oof_assignments","draws","seed"):
        if key in receipts[0] and receipts[0][key]!=receipts[1][key]:
            raise ValueError(f"Different input for scoring across arms: {key}")
    rows=pd.read_csv(args.primary/"fold_effects.csv")
    fields=["input_rep","target_rep","partition","fold"]
    coverage=rows[rows.group.ne("all")][fields+["group","n"]].copy()
    coverage=coverage.merge(rows[rows.group.eq("all")][fields+["n"]].rename(columns={"n":"total"}),
                            on=fields,validate="many_to_one")
    if len(coverage)!=40:
        # A genuinely empty group must count as zero rather than disappear.
        totals=rows[rows.group.eq("all")][fields+["n"]].rename(columns={"n":"total"})
        design=totals.merge(pd.DataFrame({"group":["high","low"]}),how="cross")
        coverage=design.merge(coverage.drop(columns=["total"]),on=fields+["group"],how="left")
        coverage["n"]=coverage.n.fillna(0).astype(int)
    coverage["fraction"]=coverage.n/coverage.total
    coverage["pass"]=coverage.fraction.ge(.1)
    axes=pd.DataFrame(axes)
    if len(axes)!=6:
        raise ValueError("Expected six signed contrasts")
    axes["point_positive"]=axes.value.gt(0)
    axes["range_above_zero"]=axes.low.gt(0)
    result=bool(axes.point_positive.all() and coverage["pass"].all())
    report={"protocol_sha256":LOCK_SHA256,"minimum_fold_group_fraction":float(coverage.fraction.min()),
            "all_twenty_fold_directions_meet_two_group_coverage":bool(coverage["pass"].all()),
            "positive_points":int(axes.point_positive.sum()),"required_points":6,
            "lower_range_above_zero":int(axes.range_above_zero.sum()),
            "advance_to_parpi":result,"range_used_as_gate":False}
    args.out.mkdir(parents=True,exist_ok=True)
    coverage.to_csv(args.out/"coverage.csv",index=False)
    axes.to_csv(args.out/"gate_results.csv",index=False)
    (args.out/"gate.json").write_text(json.dumps(report,indent=2)+"\n")
    print(axes.to_string(index=False))
    print(json.dumps(report))


if __name__=="__main__":
    main()
