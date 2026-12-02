"""Descriptive overlap check on sealed score ledgers; no training or subgroup selection."""
import argparse
from pathlib import Path
import pandas as pd

def pair_ids(frame):
    return [tuple(sorted(pair)) for pair in zip(frame.hgnc_a, frame.hgnc_b)]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atr_predictions", type=Path)
    parser.add_argument("parpi_ledger", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    paths = sorted(args.atr_predictions.glob("*/predictions.csv.gz")) if args.atr_predictions.is_dir() else [args.atr_predictions]
    atr = pd.concat([pd.read_csv(p,usecols=["hgnc_a","hgnc_b"]) for p in paths])
    para = pd.read_csv(args.parpi_ledger)
    atr_ids = set(pair_ids(atr))
    para["pair"] = pair_ids(para)
    data = []
    ids = {year: set(group.pair) for year,group in para.groupby("year")}
    assert len(atr_ids)==15750 and len(ids[2022]&ids[2023])==6257
    assert len((ids[2022]|ids[2023])&atr_ids)==177
    for (year,rep),group in para.groupby(["year","rep"]):
        novel = group.loc[~group.pair.isin(atr_ids)]
        sync = (novel.observed - novel.pred_sync).pow(2).mean()
        independent = (novel.observed - novel.pred_ind).pow(2).mean()
        data.append(dict(year=year,input_rep=rep,panel_pairs=len(group),overlap_with_atr=len(group)-len(novel),
                         pairs_absent_from_atr=len(novel),sync_mse=sync,independent_mse=independent,
                         mse_reduction_pct=100*(1-sync/independent)))
    frame = pd.DataFrame(data)
    expected = pd.read_csv(Path(__file__).with_name("pairs_absent_from_ATR.csv"))
    pd.testing.assert_frame_equal(frame,expected,atol=1e-12,rtol=1e-12)
    frame.to_csv(args.out,index=False)
if __name__=="__main__":
    main()
