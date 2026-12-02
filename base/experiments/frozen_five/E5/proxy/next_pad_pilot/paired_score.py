"""Seal a complete candidate × method panel before adjudication; score after reveal."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest

KEY=["study","a","b"]
EPS=1e-10

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def check_key(df):
    if df[KEY].isna().any().any() or any(not (x and x==x.strip()) for col in KEY for x in df[col]):
        raise ValueError("Blank/non-canonical study or gene identifiers.")
    if not df.a.lt(df.b).all():
        raise ValueError("Use canonical a < b (lexical order) and flip the sign if input order was reversed.")

def read_pred(path):
    f=pd.read_csv(path,dtype={c:"string" for c in KEY+["method"]})
    if set(f.columns)!=set(KEY+["method","rate","duration"]):
        raise ValueError("Predictions require exactly study,a,b,method,rate,duration.")
    check_key(f)
    if f.duplicated(KEY+["method"]).any() or f.method.isna().any() or (f.method.str.len()==0).any():
        raise ValueError("Duplicate keys or blank method")
    if not np.isfinite(f[["rate","duration"]].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite predictions; document ineligibility before creating the common panel.")
    return f

def distribution(pairs):
    parent={}
    def root(g):
        parent.setdefault(g,g)
        while parent[g]!=g:
            parent[g]=parent[parent[g]]
            g=parent[g]
        return g
    for a,b in pairs:
        p,q=root(a),root(b)
        if p!=q:
            parent[max(p,q)]=min(p,q)
    return {g:root(g) for g in parent}

def build_lock(args):
    f=read_pred(args.pred)
    if args.ours in args.controls or len(args.controls)!=len(set(args.controls)):
        raise ValueError("Distinct test and reference models required")
    if set(f.method)!=set([args.ours]+args.controls):
        raise ValueError("Requested methods do not match predictions")
    if f.groupby(KEY).size().ne(1+len(args.controls)).any():
        raise ValueError("Missing comparator on one or more pairs")
    obj={"prediction_sha256":digest(args.pred),"scorer_sha256":digest(Path(__file__)),
         "candidate":args.ours,"comparators":args.controls,"zero_margin":EPS,
         "queries_per_study":f[f.method==args.ours].groupby("study").size().to_dict(),
         "orientation":"canonical A is +1; zero or abs(score)<=1e-10 is a tie",
         "candidate_priority":"both endpoints correct on all and true switch pairs; report stable retention across each registered comparator"}
    args.lock.parent.mkdir(parents=True,exist_ok=True)
    with args.lock.open("x") as h:
        h.write(json.dumps(obj,indent=2)+"\n")

def unique_matching(pairs):
    edge_key=lambda p: hashlib.sha256(("PaD-fixed-gene-disjoint-v1|"+"|".join(p)).encode()).digest()
    used=set()
    chosen=set()
    for p in sorted(pairs,key=edge_key):
        _,a,b=p
        if a not in used and b not in used:
            chosen.add(p)
            used.update([a,b])
    return chosen

def conditional_full_reversal(group_totals):
    """Sum exact sign-flip null over independent, exchangeable complete gene components."""
    totals=[int(x) for x in group_totals if x!=0]
    if not totals:
        return 1.
    counts=Counter({0:1})
    for v in totals:
        next_counts=Counter()
        for k,n in counts.items():
            next_counts[k+v]+=n
            next_counts[k-v]+=n
        counts=next_counts
    return sum(n for k,n in counts.items() if k>=sum(totals))/(2**len(totals))

def paired_result(z,at):
    g=int(z.delta.eq(1).sum())
    l=int(z.delta.eq(-1).sum())
    comps=z.groupby("component").delta.sum()
    return {**at,"n":len(z),"candidate_both":int(z.ours_ok.sum()),"control_both":int(z.control_ok.sum()),
            "gains":g,"losses":l,"net":g-l,"delta_fraction":(g-l)/len(z) if len(z) else np.nan,
            "paired_one_sided_p":binomtest(g,g+l,.5,alternative="greater").pvalue if g+l else 1.,
            "components":len(comps),"components_with_nonzero_net":int(comps.ne(0).sum()),
            "component_signflip_p":conditional_full_reversal(comps),
            "control_correct_retained":int((z.ours_ok & z.control_ok).sum()),
            "false_switches_candidate":int((~z.actual_switch & z.ours_called).sum()),
            "false_switches_control":int((~z.actual_switch & z.control_called).sum()),
            "switch_declared_candidate":int(z.ours_called.sum()),
            "switched_but_orientation_reversed_candidate":int((z.actual_switch & z.ours_called & ~z.ours_ok).sum())}

def score(args):
    conf=json.loads(args.lock.read_text())
    if digest(args.pred)!=conf["prediction_sha256"] or digest(Path(__file__))!=conf["scorer_sha256"]:
        raise ValueError("Lock mismatch (score table or scorer changed after seal).")
    f=read_pred(args.pred)
    truth=pd.read_csv(args.truth,dtype={c:"string" for c in KEY})
    if set(truth.columns)!=set(KEY+["y_rate","y_duration"]):
        raise ValueError("Reference columns: study,a,b,y_rate,y_duration")
    check_key(truth)
    if truth.duplicated(KEY).any():
        raise ValueError("References require one adjudicated row per study and pair; repeats cannot be counted as separate dyads.")
    for col in ["y_rate","y_duration"]:
        if not truth[col].dropna().isin([-1,0,1]).all():
            raise ValueError("Reference requires +/-1; blank or zero = unresolved.")
        truth[col]=truth[col].replace(0,np.nan)
    ours=conf["candidate"]
    base=f[f.method==ours][KEY].copy()
    extra=truth.merge(base,on=KEY,how="left",indicator=True).query("_merge=='left_only'")
    base=base.merge(truth,on=KEY,how="left",validate="one_to_one")
    base["reference_count"]=base[["y_rate","y_duration"]].count(axis=1)
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError("Output directory must be empty; preserve previous runs.")
    args.out.mkdir(exist_ok=True,parents=True)
    base.to_csv(args.out/"reference_coverage.csv",index=False)
    extra[KEY].to_csv(args.out/"reference_outside_seal.csv",index=False)
    summary,ledger,deletions,endpoint_rows=[],[],[],[]
    def export(method):
        subset=f[f.method==method][KEY+["rate","duration"]]
        return base.merge(subset,on=KEY,validate="one_to_one")
    for study, panel in base.groupby("study"):
        pool=panel[KEY]
        comps=distribution(list(pool[["a","b"]].itertuples(index=False,name=None)))
        disjoint=unique_matching(list(pool.itertuples(index=False,name=None)))
        p_ours=export(ours).query("study==@study")
        for ref in conf["comparators"]:
            control=export(ref).query("study==@study")
            x=p_ours.merge(control[KEY+["rate","duration"]],on=KEY,validate="one_to_one",suffixes=("_ours","_control"))
            x["control"]=ref
            for model in ["ours","control"]:
                calls=[]
                for task in ["rate","duration"]:
                    margin=x[task+"_"+model]
                    call=np.sign(margin).where(margin.abs()>EPS,0)
                    name=model+"_"+task+"_call"
                    x[name]=call.astype(int)
                    calls.append(name)
                    y=x["y_"+task]
                    if model=="ours" and ref!=conf["comparators"][0]:
                        continue
                    for scop,mask in [("all_adjudicated",y.notna()),("one_endpoint_only",y.notna()&x.reference_count.eq(1))]:
                        endpoint_rows.append(dict(study=study,method=ours if model=="ours" else ref,task=task,
                            subset=scop,n=int(mask.sum()),correct=int((mask&y.eq(call)).sum())))
                x[model+"_ok"]=x[calls[0]].eq(x.y_rate)&x[calls[1]].eq(x.y_duration)
                x[model+"_called"]=(x[calls[0]]*x[calls[1]]<0)
            z=x[x.reference_count==2].copy()
            z["actual_switch"]=z.y_rate.ne(z.y_duration).astype(bool)
            z["delta"]=z.ours_ok.astype(int)-z.control_ok.astype(int)
            z["component"]=z.a.map(comps)
            z["fixed_disjoint"]=[key in disjoint for key in z[KEY].itertuples(index=False,name=None)]
            ledger.append(z)
            genes=sorted(set(pool.a)|set(pool.b))
            for name,sub in [("all",z),("true_switch",z[z.actual_switch]),("true_stable",z[~z.actual_switch])]:
                for kind,q in [("complete_panel",sub),("fixed_gene_disjoint",sub.loc[sub.fixed_disjoint.astype(bool)])]:
                    summary.append(paired_result(q,dict(study=study,control=ref,subset=name,scope=kind)))
                for gene in genes:
                    q=sub[~(sub.a.eq(gene)|sub.b.eq(gene))]
                    deletions.append(dict(study=study,control=ref,subset=name,excluded_gene=gene,
                        remaining=len(q),remaining_net=int(q.delta.sum()),gains=int(q.delta.eq(1).sum()),losses=int(q.delta.eq(-1).sum())))
    pd.DataFrame(summary).to_csv(args.out/"paired_results.csv",index=False)
    pd.concat(ledger,ignore_index=True).to_csv(args.out/"pair_ledger.csv",index=False)
    pd.DataFrame(deletions).to_csv(args.out/"leave_gene_out.csv",index=False)
    pd.DataFrame(endpoint_rows).to_csv(args.out/"endpoint_support.csv",index=False)
    (args.out/"audit.json").write_text(json.dumps(dict(lock_sha256=digest(args.lock),reference_sha256=digest(args.truth),
        reference_rows_outside_seal=len(extra),other_unobserved="retained in reference_coverage.csv"),indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    s=p.add_subparsers(dest="action",required=True)
    q=s.add_parser("seal")
    q.add_argument("pred",type=Path)
    q.add_argument("lock",type=Path)
    q.add_argument("--ours",required=True)
    q.add_argument("--controls",required=True,nargs="+")
    q=s.add_parser("score")
    for n in ["pred","lock","truth","out"]:
        q.add_argument(n,type=Path)
    a=p.parse_args()
    (build_lock if a.action=="seal" else score)(a)
