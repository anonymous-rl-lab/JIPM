"""Score two sealed ATR kernel predictions and a pre-outcome moderator.

Run only after all twenty predictions and the outcome-free moderator have been
written. All-targets data are opened only after the inputs and design validate.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

DIRS = ((1, 2), (2, 1))
PARTS = (0, 1)
N_GENE = 178
N_PAIR = 15750
N_DRAW = 2000
SEED = 20261130
PROTOCOL_SHA256 = "62621c6973e0e0cd03111236c9337dce91904cbc933cde7c18fea1bae7a72ca0"
KEY = ["input_rep", "partition", "fold", "row_id", "pair_id", "gene_a", "gene_b"]
IDS = ["row_id", "pair_id", "gene_a", "gene_b", "hgnc_a", "hgnc_b"]
MODELS = ["sync", "independent"]
SCOPES = ("all", "high", "low")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_available_fit_receipts(paths, checksum_by_fit):
    verified = 0
    for path in paths:
        hashes = {"receipt.json": "output_sha256", "training_complete.json": "predictions_sha256"}
        checks = [(path.parent/name, key) for name, key in hashes.items() if (path.parent/name).is_file()]
        for ledger, key in checks:
            receipt = json.loads(ledger.read_text())
            require(receipt[key] == checksum_by_fit[path.parent.name], f"Fit receipt differs: {path.parent.name}")
        verified += bool(checks)
    require(verified in (0,len(paths)), "Only some input folds have fit receipts")
    return verified


def write_frame(frame, path):
    compress = {"method": "gzip", "mtime": 0} if path.suffix == ".gz" else None
    frame.to_csv(path, index=False, compression=compress)


def read_design(paths, moderator):
    candidate = pd.concat(
        [pd.read_csv(p, float_precision="round_trip") for p in paths], ignore_index=True
    ).rename(columns={"repeat": "partition"})
    require(len(candidate) == 4*N_PAIR, "Incomplete 20-fold design")
    require(not candidate[KEY].duplicated().any(), "Duplicated prediction rows")
    require(not candidate[IDS].isna().any().any(), "Missing relation IDs")
    require(not any(name in candidate for name in ("observed", "rep1_target", "rep2_target")),
            "Expected prediction-only fit artifacts")
    require(np.isfinite(candidate[["pred_"+m for m in MODELS]]).all().all(), "Nonfinite predictions")
    for inp, target in DIRS:
        for part in PARTS:
            for fold in range(5):
                group = candidate.query("input_rep==@inp and target_rep==@target and partition==@part and fold==@fold")
                require(len(group) == N_PAIR//5 and group.row_id.is_unique, "Incorrect split IDs or fold sizes")
    counts = candidate.groupby(["input_rep", "row_id"]).partition.agg(["size", "nunique"])
    require((counts == 2).all().all(), "Expected two distinct partitions per direction and relation")

    probe = pd.read_csv(moderator, float_precision="round_trip")
    require(len(probe) == len(candidate) and not probe[KEY].duplicated().any(),
            "Expected one prospective moderator per OOF record")
    require(set(probe.group.unique()) == {"high", "low"}, "Invalid moderator group")
    require(np.isfinite(probe[["score", "train_median"]]).all().all(), "Nonfinite moderator")
    require((probe.group.eq("high") == (probe.score > probe.train_median)).all(), "Moderator threshold mismatch")
    rows = candidate.merge(probe[KEY+["score","train_median","group"]], on=KEY, validate="one_to_one")
    require(len(rows) == len(candidate), "Predictions and moderator have different keys")
    require(rows.groupby(["input_rep","partition","fold"]).train_median.nunique().eq(1).all(),
            "A fold used multiple thresholds")
    return rows.sort_values(["input_rep","partition","fold","row_id"])


def score_observations(rows, path):
    target = pd.read_csv(path, usecols=IDS+["rep1_target", "rep2_target"], float_precision="round_trip")
    require(target.row_id.is_unique and target.pair_id.is_unique, "Original scoring table has duplicate identifiers")
    scored = rows.merge(target, on=IDS, validate="many_to_one")
    require(len(scored) == len(rows), "Mismatched target relation")
    scored["observed"] = np.where(scored.target_rep.eq(1), scored.rep1_target, scored.rep2_target)
    require(np.isfinite(scored.observed).all(), "Nonfinite evaluation target")
    scored = scored.drop(columns=["rep1_target","rep2_target"])
    for model in MODELS:
        scored["SE_"+model] = (scored["pred_"+model]-scored.observed)**2
    scored["gain"] = scored.SE_independent - scored.SE_sync
    return scored


def make_pair_data(scored):
    blocks = []
    ledger = []
    pivot = []
    gene_map = None
    for inp, target in DIRS:
        parts = [scored.query("input_rep==@inp and partition==@part").sort_values("row_id").reset_index(drop=True)
                 for part in PARTS]
        a,b = parts
        require(a[IDS+["observed"]].equals(b[IDS+["observed"]]), "Paired outcome/ordering mismatch")
        if gene_map is None:
            gene_map = a[IDS].copy()
        require(a[IDS].equals(gene_map),"Both directions must use the same 15,750 pairs")
        sy = np.column_stack([p.SE_sync for p in parts])
        ind = np.column_stack([p.SE_independent for p in parts])
        high = np.column_stack([p.group.eq("high") for p in parts])
        full = a[IDS+["input_rep","target_rep","observed"]].copy()
        for part,p in enumerate(parts):
            for col in ["fold","group","score","train_median","pred_sync","pred_independent","gain"]:
                full[f"{col}_p{part}"] = p[col]
        for scope, flag in zip(SCOPES, [np.ones_like(high),high,~high]):
            mass = flag.mean(axis=1)
            sums = np.column_stack([mass,(sy*flag).mean(axis=1),(ind*flag).mean(axis=1)])
            blocks.append(sums)
            pivot.append((inp, target, scope))
            full["n_partitions_"+scope] = (2*mass).astype(int)
            if scope=="all":
                full["mse_sync"] = sums[:,1]
                full["mse_independent"] = sums[:,2]
                full["gain"] = sums[:,2]-sums[:,1]
        full["group_disagrees_across_partitions"] = high[:,0] != high[:,1]
        ledger.append(full)
    return gene_map, np.column_stack(blocks), pivot, pd.concat(ledger,ignore_index=True)


def shared_draws(gene_map, values):
    genes,idx=np.unique(np.r_[gene_map.hgnc_a.to_numpy(str),gene_map.hgnc_b.to_numpy(str)],
                        return_inverse=True)
    i,j=np.split(idx,2)
    require(len(genes)==N_GENE and (i!=j).all(), "Unexpected screening universe")
    rng=np.random.default_rng(SEED)
    # One identical gene-node draw for all directions, scopes and models.
    sampled=[]
    for start in range(0,N_DRAW,64):
        n=min(64,N_DRAW-start)
        nodes=rng.multinomial(N_GENE,np.full(N_GENE,1/N_GENE),size=n)
        weights=nodes[:,i].astype(float) * nodes[:,j]
        sampled.append(weights @ values)
    return np.vstack(sampled)


def q(draws, prefix):
    lo,hi=np.quantile(draws,[.025,.975])
    return {prefix+"_lo":float(lo),prefix+"_hi":float(hi)}


def summary(values, draws, pivot, ledger):
    rows=[]
    grp_gains={}
    concentration=[]
    diagnostic_policy=[]
    parts_summary={}
    total=values.sum(axis=0)
    for k,(inp,tar,scope) in enumerate(pivot):
        dims=slice(3*k,3*k+3)
        mass,s_y,i_y=total[dims]
        sync,ind=s_y/mass,i_y/mass
        z=draws[:,dims]
        require((z[:,0]>0).all(),"Empty resampled stratum")
        dd=(z[:,2]-z[:,1])/z[:,0]
        pct=100*(1-z[:,1]/z[:,2])
        gm=i_y/mass-s_y/mass
        grp_gains[inp,scope]=(gm,dd)
        parts_summary[inp,scope]=(total[dims],draws[:,dims])
        arr=values[:,dims]
        pair_gain=arr[:,2]-arr[:,1]
        keep=arr[:,0]>0
        rows.append(dict(input_rep=inp,target_rep=tar,scope=scope,n_pairs=int(keep.sum()),
                         n_oof_assignments=int(2*mass),pair_equivalent=mass,
                         sync_mse=sync,independent_mse=ind,
                         gain=gm,**q(dd,"gain"),pct=100*(1-sync/ind),**q(pct,"pct"),
                         pairs_sync_better=int((pair_gain[keep]>0).sum()),
                         pairs_sync_worse=int((pair_gain[keep]<0).sum()),
                         ties=int((pair_gain[keep]==0).sum())))
    for inp,tar in DIRS:
        hi,bh=grp_gains[inp,"high"]
        lo,bl=grp_gains[inp,"low"]
        part=ledger[ledger.input_rep.eq(inp)]
        concentration.append(dict(input_rep=inp,target_rep=tar,
                                  gain_high=hi,gain_low=lo,high_minus_low=hi-lo,
                                  **q(bh-bl,"high_minus_low"),stable_high=int((part.n_partitions_high==2).sum()),
                                  stable_low=int((part.n_partitions_high==0).sum()),
                                  changed_membership=int(part.group_disagrees_across_partitions.sum())))
        (all_t,all_d)=parts_summary[inp,"all"]
        high_t,high_d=parts_summary[inp,"high"]
        low_t,low_d=parts_summary[inp,"low"]
        # High -> aligned; low -> separately symmetrized. These model choices
        # use only the pre-outcome moderator. Never use this analysis to retune.
        m_policy=(high_t[1]+low_t[2])/all_t[0]
        bd_policy=(high_d[:,1]+low_d[:,2])/all_d[:,0]
        for name,col in [("always_sync",1),("always_independent",2)]:
            m_ref=all_t[col]/all_t[0]
            bd_ref=all_d[:,col]/all_d[:,0]
            diagnostic_policy.append(dict(input_rep=inp,target_rep=tar,reference=name,
                                          candidate="sync_if_high",candidate_mse=m_policy,
                                          reference_mse=m_ref,gain=m_ref-m_policy,
                                          **q(bd_ref-bd_policy,"gain"),
                                          pct=100*(1-m_policy/m_ref),**q(100*(1-bd_policy/bd_ref),"pct")))
    return pd.DataFrame(rows),pd.DataFrame(concentration),pd.DataFrame(diagnostic_policy)


def summaries_by_split(scored):
    keys=["input_rep","target_rep","partition","fold"]
    aggregations={"n":("gain","size"),"gain":("gain","mean"),
                  "sync_mse":("SE_sync","mean"),"independent_mse":("SE_independent","mean")}
    overall=scored.groupby(keys,as_index=False).agg(**aggregations).assign(group="all")
    grouped=scored.groupby(keys+["group"],as_index=False).agg(**aggregations)
    changes=pd.concat([overall,grouped],ignore_index=True)
    changes["pct"]=100*(1-changes.sync_mse/changes.independent_mse)
    return changes.sort_values(keys+["group"])


def extremes(ledger):
    records=[]
    for inp,tar in DIRS:
        selected=ledger.query("input_rep==@inp")
        for direction,mask,asc in [("improvement", selected.gain>0,False),("deterioration",selected.gain<0,True)]:
            top=selected[mask].sort_values(["gain","pair_id"],ascending=[asc,True]).head(12)
            records.append(top.assign(change=direction,rank=np.arange(1,len(top)+1)))
    return pd.concat(records,ignore_index=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fits",type=Path,required=True)
    parser.add_argument("--moderator",type=Path,required=True)
    parser.add_argument("--targets",type=Path,required=True)
    parser.add_argument("--protocol",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    require(args.protocol.is_file(),"Missing frozen protocol")
    phash=digest(args.protocol)
    require(phash == PROTOCOL_SHA256, "Unknown protocol checksum")
    paths=sorted(args.fits.glob("*/predictions.csv.gz"))
    require(len(paths)==20,f"Expected 20 completed fits, found {len(paths)}")
    provenance={p.parent.name:digest(p) for p in paths}
    receipts_checked=verify_available_fit_receipts(paths,provenance)
    d=read_design(paths,args.moderator)
    scored=score_observations(d,args.targets)
    gene_map, values, keys, ledger=make_pair_data(scored)
    total, effect_mod, policy=summary(values,shared_draws(gene_map,values),keys,ledger)
    args.output.mkdir(exist_ok=True,parents=True)
    for frame,name in [(total,"effects.csv"),(effect_mod,"moderator_contrast.csv"),
                       (policy,"diagnostic_policy.csv"),(summaries_by_split(scored),"fold_effects.csv"),(ledger,"all_pairs.csv.gz"),
                       (scored,"all_oof.csv.gz"),(extremes(ledger),"largest_changes.csv")]:
        write_frame(frame,args.output/name)
    report={"scoring_design":"Paired panel-specific fixed fits, losses averaged by unordered pair across both outer partition repeats.",
            "stratification":"Classification per OOF record using training-fold marker median. Within each subgroup each participating OOF record contributes half a pair-equivalent.",
            "draws":N_DRAW,"seed":SEED,"genes":N_GENE,"pairs_per_direction":N_PAIR,
            "oof_assignments":len(scored),"prediction_sha256":provenance,"fit_receipts_verified":receipts_checked,
            "moderator_sha256":digest(args.moderator),"target_sha256":digest(args.targets),
            "protocol_sha256":phash}
    (args.output/"scoring_receipt.json").write_text(json.dumps(report,indent=2)+"\n")
    print(total.to_string(index=False))
    print(effect_mod.to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
