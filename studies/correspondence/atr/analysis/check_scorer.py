"""Validate numerical operations on previously published ATR predictions.

Label the old mixed kernel as candidate and the original additive predictor as
reference purely to test numerical parity of the scoring implementation. The
moderator here is artificial and is used only to test mixed membership math.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from score_alignment import make_pair_data, shared_draws, summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-results",type=Path,required=True)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    d=pd.read_csv(args.reference_results/"all_oof.csv.gz",float_precision="round_trip").rename(
        columns={"repeat":"partition","PaD":"pred_sync","additive":"pred_independent"})
    d["group"]=np.where((d.row_id%5<2) ^ ((d.partition==1) & (d.row_id%13==0)),"high","low")
    d["score"]=d.row_id.astype(float);d["train_median"]=1.
    for m in ("sync","independent"):
        d["SE_"+m]=(d["pred_"+m]-d.observed)**2
    d["gain"]=d.SE_independent-d.SE_sync
    gm,v,ix,l=make_pair_data(d)
    s,he,pol=summary(v,shared_draws(gm,v),ix,l)
    ref=pd.read_csv(args.reference_results/"summary.csv").query("candidate=='PaD' and baseline=='additive'")
    errors={}
    for row in s.itertuples(index=False):
        direct=d[d.input_rep.eq(row.input_rep)]
        if row.scope=="all":
            archive=ref[ref.input_rep.eq(row.input_rep)].iloc[0]
            for k0,k1 in [('sync_mse','candidate_mse'),('independent_mse','baseline_mse'),
                          ('gain','mse_reduction'),('gain_lo','abs_ci_lo'),('gain_hi','abs_ci_hi'),
                          ('pct','reduction_percent'),('pct_lo','pct_ci_lo'),('pct_hi','pct_ci_hi')]:
                errors[f"{row.input_rep}_{k0}"]=abs(getattr(row,k0)-archive[k1])
        else:
            direct=direct[direct.group.eq(row.scope)]
        np.testing.assert_allclose(row.gain,direct.gain.mean(),atol=1e-15)
    for row in he.itertuples(index=False):
        direct=d[d.input_rep.eq(row.input_rep)].groupby("group").gain.mean()
        np.testing.assert_allclose(row.high_minus_low,direct.high-direct.low,atol=1e-15)
    for row in pol.itertuples(index=False):
        direct=d[d.input_rep.eq(row.input_rep)]
        y=np.where(direct.group.eq("high"),direct.SE_sync,direct.SE_independent)
        np.testing.assert_allclose(row.candidate_mse,np.mean(y),atol=1e-15)
    assert max(errors.values()) < 1e-10, errors
    log={"checks":"Archived two-direction MSEs, absolute/relative gains and four range endpoints for 2,000 HGNC-node draws; artificial-strata split membership and policy arithmetic from direct OOF means.",
         "absolute_max_metric_disagreement":float(max(errors.values())),"status":"pass"}
    if args.output:
        args.output.write_text(json.dumps(log,indent=2)+"\n")
    print(json.dumps(log))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
