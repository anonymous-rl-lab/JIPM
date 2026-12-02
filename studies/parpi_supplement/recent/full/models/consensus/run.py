"""Source-trained shrinkage of nomination ranks on frozen candidate lists."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd


SLOT = ["scope", "source_year", "target_year", "input_rep", "anchor_id"]
KEY = SLOT + ["partner_id"]
INFO = ["anchor", "partner", "pair_id"]
RANK = ["full_rank", "eq_rank_sum", "base_worst_rank", "base_sum_rank"]
ALTS = ["rank_neighbor", "rank_functional"]
ALPHAS = range(4)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def group_id(gene):
    return int(hashlib.sha256(gene.encode()).hexdigest(), 16) % 5


def input_views(args):
    data = pd.concat([pd.read_csv(args.candidates / f"candidates_{yr}.csv.gz",
                                  usecols=KEY + INFO + RANK + ["shortlisted"])
                      for yr in (2022, 2023)], ignore_index=True)
    assert not data.duplicated(KEY).any()
    for pos, alt in enumerate(ALTS):
        p = (args.neighbor, args.functional)[pos]
        ranks = pd.read_csv(p, usecols=KEY + [alt])
        assert not ranks.duplicated(KEY).any()
        shortlist = data.loc[data.shortlisted, KEY]
        assert len(ranks.merge(shortlist, on=KEY, validate="one_to_one")) == len(shortlist) == len(ranks)
        data = data.merge(ranks, on=KEY, how="left", validate="one_to_one")
    for role in ["anchor", "partner"]:
        ids = data[role + "_id"].unique()
        data[role + "_group"] = data[role + "_id"].map({g: group_id(g) for g in ids})
    return data


def construct_training_set(frame, truth, excluded):
    frame = frame.loc[frame.anchor_group.ne(excluded) & frame.partner_group.ne(excluded)].copy()
    frame = frame.merge(truth, on="pair_id", validate="many_to_one")
    assert not frame[["rho1", "rho2"]].isna().any().any()
    frame = frame.sort_values(KEY)
    n = frame.groupby(SLOT, sort=False).partner_id.transform("size")
    frame = frame.loc[n.ge(10)].copy()
    cutoff = ((n.loc[frame.index] + 9) // 10).to_numpy()
    g = frame.groupby(SLOT, sort=False)
    rank1, rank2 = (g[f"rho{i}"].rank(method="first") for i in (1, 2))
    hit1 = rank1.le(cutoff) & frame.rho1.lt(0)
    hit2 = rank2.le(cutoff) & frame.rho2.lt(0)
    first1 = rank1.eq(1) & frame.rho1.lt(0)
    first2 = rank2.eq(1) & frame.rho2.lt(0)
    frame["strong"] = np.where(frame.input_rep.eq(0),hit1 & hit2,
                               np.where(frame.input_rep.eq(1), hit2, hit1))
    frame["exact"] = np.where(frame.input_rep.eq(1), first2, first1)
    return frame.loc[frame.shortlisted].copy()


def within_shortlist(frame, scope):
    by = ["eq_rank_sum"] if scope == "cross" else ["base_worst_rank", "base_sum_rank"]
    out = frame.sort_values(SLOT + by + ["full_rank", "partner_id"]).copy()
    out["default_rank"] = out.groupby(SLOT, sort=False).cumcount() + 1
    for col in ALTS:
        # Both experts supply unique ordinal ranks on the fixed shortlist.
        assert not out.duplicated(SLOT + [col]).any()
        out[col] = out.groupby(SLOT, sort=False)[col].rank(method="first").astype(int)
    return out


def score(frame, weight):
    # Multiply weights by six throughout to keep all ties exact.
    out = frame.copy()
    numerator = 2 * (3-weight) * out.default_rank + weight * (out.rank_neighbor + out.rank_functional)
    out["score"] = numerator / 6
    out = out.sort_values(SLOT + ["score", "default_rank", "full_rank", "partner_id"])
    out["rank_consensus"] = out.groupby(SLOT, sort=False).cumcount() + 1
    return out


def choose(train, scope):
    rows = []
    for q in ALPHAS:
        chosen = score(train, q).loc[lambda f:f.rank_consensus.eq(1)]
        rows.append({"alpha_numerator":q, "alpha_denominator":3, "slots":len(chosen),
                     "strong":int(chosen.strong.sum()), "exact":int(chosen.exact.sum())})
    result = pd.DataFrame(rows)
    valid = result if scope == "cross" else result[result.strong.ge(result.iloc[0].strong)]
    metric = "strong" if scope == "cross" else "exact"
    index = valid[metric].idxmax()
    result["chosen"] = result.index == index
    return int(result.loc[index,"alpha_numerator"]), result


def run_one(args):
    year = args.year
    data = input_views(args)
    truthfile = args.truth / f"truth_{year}.csv.gz"
    truth = pd.read_csv(truthfile,usecols=["batch","pair_id","rho1","rho2"],float_precision="round_trip")
    assert truth.batch.astype(str).str.contains(str(year)).all() and not truth.pair_id.duplicated().any()
    # All eligible source inputs must have a matched source outcome.
    training = data[data.source_year.eq(year)]
    assert training.pair_id.isin(truth.pair_id).all()
    out, log = [], []
    for held in range(5):
        allowed = construct_training_set(training, truth, held)
        for scope in ("cross", "within"):
            source = within_shortlist(allowed[allowed.scope.eq(scope)],scope)
            q, tune = choose(source, scope)
            log.append(tune.assign(train_year=year, outer=held, scope=scope))
            feature_year = year if scope == "cross" else 4045 - year
            mask = (data.shortlisted & data.scope.eq(scope) & data.source_year.eq(feature_year) &
                    data.anchor_group.eq(held))
            infer = within_shortlist(data.loc[mask],scope)
            result = score(infer,q).assign(outer=held,train_year=year,alpha_numerator=q,method="consensus")
            out.append(result)
    df = pd.concat(out,ignore_index=True).sort_values(SLOT + ["rank_consensus"])
    fields = KEY + INFO + ["method","train_year","outer","alpha_numerator","default_rank"] + ALTS + [
        "full_rank","score","rank_consensus"]
    df[fields].to_csv(args.out/f"scores_{year}.csv.gz",index=False,
                      compression={"method":"gzip","mtime":0})
    df.loc[df.rank_consensus.eq(1),fields].to_csv(args.out/f"nominations_{year}.csv",index=False)
    pd.concat(log,ignore_index=True).to_csv(args.out/f"source_tuning_{year}.csv",index=False)
    receipt = {"source_only_outcome_file":truthfile.name,"source_only_outcome_sha256":digest(truthfile),
               "source_year":year,"source_expert_files_sha256":[digest(args.neighbor),digest(args.functional)],
               "protocol_sha256":digest(Path(__file__).with_name("PROTOCOL.md")),
               "candidate_inputs_sha256":{str(y):digest(args.candidates/f"candidates_{y}.csv.gz") for y in (2022,2023)},
               "nominations_sha256":digest(args.out/f"nominations_{year}.csv"),"candidate_records":len(df)}
    (args.out/f"receipt_{year}.json").write_text(json.dumps(receipt,indent=2)+"\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["candidates","truth","neighbor","functional","out"]:
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--year",type=int,choices=[2022,2023])
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.year:
        run_one(args)
        return
    for yr in (2022,2023):
        subprocess.run([sys.executable,__file__,*sys.argv[1:],"--year",str(yr)],check=True)
    files = []
    for infix,name in [("scores","candidate_scores.csv.gz"),("nominations","nominations.csv"),
                       ("source_tuning","source_tuning.csv")]:
        ext = ".csv.gz" if infix=="scores" else ".csv"
        df = pd.concat([pd.read_csv(args.out/f"{infix}_{yr}{ext}",float_precision="round_trip")
                        for yr in (2022,2023)],ignore_index=True)
        path=args.out/name
        if infix=="scores":
            assert len(df)==6287 and not df.duplicated(KEY).any()
            df.to_csv(path,index=False,compression={"method":"gzip","mtime":0})
        else:
            if infix=="nominations":
                assert len(df)==1756 and not df.duplicated(SLOT).any()
            df.to_csv(path,index=False)
        files.append(path)
    files += [args.out/f"receipt_{yr}.json" for yr in (2022,2023)]
    (args.out/"seal.json").write_text(json.dumps({f.name:digest(f) for f in files},indent=2)+"\n")


if __name__=="__main__":
    main()
