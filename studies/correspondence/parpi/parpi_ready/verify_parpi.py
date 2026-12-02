"""Independently replay PARPi subgrouping, sealed target join, and weighted scores."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

SEEDS = (20281128,20281129,20281130)
EXPECTED = {2022:(36807,6486),2023:(35408,6258)}
KEY = ["row_id","pair_id","hgnc_a","hgnc_b","group"]


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest()


def matrix_check(actual, expected, bound=2.e-11):
    np.testing.assert_allclose(actual,expected,rtol=0,atol=bound)
    return float(np.max(np.abs(np.asarray(actual)-np.asarray(expected))))


def reconstruct_cell(run_dir, original, yr, rep, seal):
    # No outcomes in this step. Check each pair and parent against original split definitions.
    records = pd.read_csv(original/str(yr)/"data/eligible_features.csv",usecols=KEY)
    records = records.sort_values("row_id",ignore_index=True)
    train = records[records.group.isin(["train","development"])]
    query = records[records.group.eq("primary_pair_test")].copy()
    expect = pd.concat([train,query]).row_id.to_numpy()
    nt,nq = EXPECTED[yr]
    assert len(train)==nt and len(query)==nq and set(query.pair_id).isdisjoint(train.pair_id)
    known = set(train.hgnc_a) | set(train.hgnc_b)
    assert set(query.hgnc_a).union(query.hgnc_b) <= known
    ids = query.row_id.to_numpy()
    sync,ind,probe,n = [],[],[],[]
    for seed in SEEDS:
        d = run_dir/f"seeds/{yr}_D{rep}/{seed}/seed.npz"
        checksum = sha(d)
        assert checksum==seal["seed_files_sha256"][str(d.relative_to(run_dir))]
        receipt=json.loads((d.parent/"receipt.json").read_text())
        assert receipt["seed_sha256"]==checksum and receipt["read_query_targets"] is False
        with np.load(d) as z:
            assert np.array_equal(z["row_id"],expect)
            assert np.array_equal(z["is_query"],np.isin(expect,ids))
            assert np.array_equal(z["probe_n"],1536-np.isin(expect,z["landmark_row_id"]).astype(int))
            probe.append(z["probe_ssq"]);n.append(z["probe_n"])
            sync.append(z["pred_sync"][nt:]);ind.append(z["pred_ind"][nt:])
    rms = np.sqrt(np.sum(probe,axis=0)/np.sum(n,axis=0))
    threshold=np.quantile(rms[:nt],0.5)
    query["rms"]=rms[nt:]
    query["threshold"]=threshold
    query["high"]=rms[nt:]>threshold
    query["pred_sync"]=np.mean(sync,axis=0)
    query["pred_ind"]=np.mean(ind,axis=0)
    return query


def independent_summary(rows, node_draws, genes):
    high=rows.high.to_numpy()
    errors={}
    ia=genes.get_indexer(rows.hgnc_a)
    ib=genes.get_indexer(rows.hgnc_b)
    assert (ia>=0).all() and (ib>=0).all() and np.all(ia!=ib)
    for start in range(0,len(node_draws),64):
        block=node_draws[start:start+64]
        w=block[:,ia]*block[:,ib]
        local={}
        for group,flag in (("all",np.ones_like(high)),("high",high),("low",~high)):
            counts=w[:,flag].sum(axis=1)
            assert counts.min()>0
            sync=(w[:,flag]*rows.loc[flag,"sync_se"].to_numpy()).sum(axis=1)/counts
            ind=(w[:,flag]*rows.loc[flag,"ind_se"].to_numpy()).sum(axis=1)/counts
            # Gain is averaged directly from per-pair differences, independently of model MSEs.
            gain=(w[:,flag]*rows.loc[flag,"gain"].to_numpy()).sum(axis=1)/counts
            for metric,val in (("mse_sync",sync),("mse_ind",ind),("gain",gain),("relative_gain_pct",100*gain/ind)):
                local[f"{group}_{metric}"]=val
        local["high_minus_low"]=local["high_gain"]-local["low_gain"]
        for k,val in local.items():
            errors.setdefault(k,[]).append(val)
    return {k: np.concatenate(v) for k,v in errors.items()}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for flag in ("run","original","results","out"):
        ap.add_argument("--"+flag,type=Path,required=True)
    ap.add_argument("--targets",type=Path,help="Optional separate root for native scoring-label files")
    args=ap.parse_args()
    # Native scoring receipt ensures release of held-out labels by the scoring lead.
    source_receipt=json.loads((args.results/"score_receipt.json").read_text())
    seal_file=args.run/"seal/prediction_seal.json"
    seal=json.loads(seal_file.read_text())
    assert sha(seal_file)==source_receipt["prediction_seal_sha256"]
    assert len(seal["seed_files_sha256"])==12
    native=pd.read_csv(args.results/"summary.csv",float_precision="round_trip").set_index(["year","input_rep"])
    records=pd.read_csv(args.results/"pair_ledger.csv.gz",float_precision="round_trip")
    native_top=pd.read_csv(args.results/"top_changes.csv",float_precision="round_trip")
    assert len(records)==25488 and len(native)==4
    genes=pd.Index(sorted(set(records.hgnc_a).union(records.hgnc_b)))
    rng=np.random.default_rng(20261130)
    weights=np.vstack([np.ones(len(genes),int),*[rng.multinomial(len(genes),np.full(len(genes),1/len(genes))) for _ in range(2000)]])
    report={"input_receipt_sha256":sha(args.results/"score_receipt.json"),"bootstrap_genes":len(genes),"cells":[]}
    for year in EXPECTED:
        label_path=(args.targets or args.original)/str(year)/"scoring_targets/test_targets.csv"
        assert sha(label_path)==source_receipt["target_sha256"][str(year)]
        label=pd.read_csv(label_path,float_precision="round_trip",usecols=KEY+["rep1_target","rep2_target"])
        label=label.query("group=='primary_pair_test'")
        for rep in (1,2):
            expected=reconstruct_cell(args.run,args.original,year,rep,seal)
            cell=expected.merge(label[KEY+[f"rep{3-rep}_target"]],on=KEY,validate="one_to_one")
            assert len(cell)==len(label)==len(expected)
            cell["observed"]=cell[f"rep{3-rep}_target"]
            for m in ("sync","ind"):
                cell[f"{m}_se"]=np.square(cell["observed"]-cell[f"pred_{m}"])
            cell["gain"]=cell.ind_se-cell.sync_se
            logged=records.query("year==@year and rep==@rep").set_index("row_id").loc[cell.row_id]
            assert np.array_equal(cell.high,logged.high) and (logged.target_rep==3-rep).all()
            assert np.array_equal(cell.pair_id,logged.pair_id)
            rebuilt=["threshold","rms","pred_sync","pred_ind","observed","sync_se","ind_se","gain"]
            row_err=matrix_check(cell[rebuilt],logged[rebuilt])
            n_entry=native.loc[(year,rep)]
            assert n_entry.n==len(cell) and n_entry.high_n==cell.high.sum() and n_entry.low_n==(~cell.high).sum()
            assert n_entry.improved_pairs==(cell.gain>0).sum() and n_entry.worsened_pairs==(cell.gain<0).sum()
            assert n_entry.ties==(cell.gain==0).sum()
            assert n_entry.coverage_ok==(.1<=cell.high.mean()<=.9)
            max_err=0.
            stats=independent_summary(cell,weights,genes)
            for field,x in stats.items():
                verified=np.r_[x[0],np.quantile(x[1:],[.025,.975])]
                ref=n_entry[[field,field+"_lo",field+"_hi"]].astype(float)
                max_err=max(max_err,matrix_check(verified,ref))
            most={}
            for order,how in (("improved",False),("worsened",True)):
                ranked=cell.sort_values(["gain","pair_id"],ascending=[how,True]).head(10)
                native_order=native_top.query("year==@year and rep==@rep and change==@order")
                assert np.array_equal(ranked.pair_id,native_order.pair_id)
                most[order]=native_order.iloc[0].gene_a+"–"+native_order.iloc[0].gene_b
            report["cells"].append(dict(year=year,rep=rep,cell_rows=len(cell),max_row_disagreement=row_err,
                        max_any_MSE_gain_or_interval_disagreement=max_err,top10_each_sign_verified=True,
                        extremes=most,sync_mse=stats["all_mse_sync"][0],independent_mse=stats["all_mse_ind"][0],
                        overall_pct=stats["all_relative_gain_pct"][0],high_minus_low=stats["high_minus_low"][0]))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(report,ensure_ascii=False))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
