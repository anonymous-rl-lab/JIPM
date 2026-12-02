"""Collect fixed ATR predictions and score real vs stable dossiers on matched query pairs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import LinAlgError, lstsq, solve
from threadpoolctl import threadpool_limits

MAPS = ["real", "perm01", "perm02", "perm03", "perm04", "perm05"]
REGIMES = ["seen", "unseen"]
ARMS = ["independent", "synchronous"]
COMPONENTS = ["total", "parent", "combination"]
SEED = 20261130
ID_COLS = ["row_id", "pair_id", "hgnc_a", "hgnc_b", "gene_a", "gene_b"]

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read_table(path):
    return pd.read_csv(path, float_precision="round_trip")

def collect(prepared, fits, archive, target_path=None):
    target_path = target_path or prepared / "data" / "all_targets_FOR_SCORING.csv"
    targets = read_table(target_path).set_index("row_id", drop=False)
    groups, forecast, observed = [], [], []
    locked_files = {"scoring_target": digest(target_path)}
    split_files = sorted((prepared / "protocol" / "splits").glob("b*_seen.json"))
    if len(split_files) != 3:
        raise ValueError(f"Expected the three locked test blocks, found {split_files}")
    for blockid, splitfile in enumerate(split_files):
        block = splitfile.stem.rsplit("_", 1)[0]
        ids = sorted(json.loads(splitfile.read_text())["outer_test"])
        frame = targets.loc[ids].copy().reset_index(drop=True)
        if frame["pair_id"].duplicated().any() or frame["hgnc_a"].eq(frame["hgnc_b"]).any():
            raise ValueError("Nonunique query graph")
        frame["outer_block"] = blockid
        values = np.empty((len(frame),len(REGIMES),len(MAPS),2,len(ARMS)))
        for c, regime in enumerate(REGIMES):
            split = f"{block}_{regime}"
            path = splitfile.parent / f"{split}.json"
            if sorted(json.loads(path.read_text())["outer_test"]) != ids:
                raise ValueError(f"Query sets differ at {path}")
            locked_files[f"splits/{path.name}"] = digest(path)
            for m, mapping in enumerate(MAPS):
                for d in [1,2]:
                    folder = fits / mapping / f"{split}_D{d}_Y{3-d}"
                    p = folder / "predictions.csv.gz"
                    if not (folder / "training_complete.json").is_file():
                        raise ValueError(f"Missing fit completion receipt: {folder}")
                    f = read_table(p).sort_values("row_id").reset_index(drop=True)
                    if not f[ID_COLS].equals(frame[ID_COLS]) or not f["split"].eq(split).all():
                        raise ValueError(f"Target identity mismatch: {p}")
                    if not f["input_rep"].eq(d).all() or not f["target_rep"].eq(3-d).all():
                        raise ValueError(f"Target direction mismatch: {p}")
                    values[:,c,m,d-1,:] = f[["pred_independent","pred_sync"]]
                    locked_files[str(p.relative_to(fits))] = digest(p)
        groups.append(frame[ID_COLS + ["outer_block"]])
        forecast.append(values)
        observed.append(frame[["rep2_target","rep1_target"]].to_numpy())
    frame = pd.concat(groups, ignore_index=True)
    y = np.concatenate(observed)
    pred = np.concatenate(forecast)
    if frame.row_id.duplicated().any() or frame.pair_id.duplicated().any() or not np.isfinite(pred).all() or not np.isfinite(y).all():
        raise ValueError("Repeated query or nonfinite values")
    archive.parent.mkdir(parents=True, exist_ok=True)
    columns = {col: frame[col].to_numpy(dtype=str) for col in ID_COLS if col != "row_id"}
    np.savez_compressed(archive, row_id=frame.row_id.to_numpy(dtype=np.int64), outer_block=frame.outer_block,
                        **columns, target=y, predictions=pred, regimes=REGIMES, mapping=MAPS, arms=ARMS,
                        input_rep=[1,2], target_rep=[2,1])
    (archive.parent / "prediction_sources_sha256.json").write_text(json.dumps(locked_files, indent=2)+"\n")
    print(f"Sealed {len(frame)} targets and {len(locked_files)-7} paired-arm fits at {archive}")

def prepare_projection(errors, block, graph):
    """Residualize after prediction, separately on the query pairs of each disjoint block."""
    terms = np.empty((*errors.shape,3))
    energies = []
    matrices = []
    max_orth, max_pythagoras = 0., 0.
    for b in np.unique(block):
        rows = block == b
        localgenes, localidx = np.unique(graph[rows], return_inverse=True)
        n = len(localgenes)
        a,h = localidx.reshape(-1,2).T
        design = np.zeros((len(a), n))
        design[np.arange(len(a)),a] = design[np.arange(len(a)),h] = 1.
        raw = errors[rows].reshape(len(a),-1)
        parent = design @ solve(design.T @ design, design.T @ raw, assume_a="pos")
        res = raw-parent
        energy = np.stack([raw**2,parent**2,res**2], axis=-1)
        terms[rows] = energy.reshape((*errors[rows].shape,3))
        sum_energies = energy.mean(axis=0)
        max_orth = max(max_orth,float(np.max(np.abs(design.T @ res))))
        max_pythagoras = max(max_pythagoras,float(np.max(np.abs(sum_energies[:,0] - sum_energies[:,1:].sum(axis=-1)))))
        energies.append(terms[rows].mean(axis=0))
        adj = np.zeros((n,n))
        adj[a,h] = adj[h,a] = 1.
        response = np.zeros((raw.shape[1],n,n))
        response[:,a,h] = response[:,h,a] = raw.T
        matrices.append((localgenes,adj,response))
    if max_pythagoras > 1.e-11 or max_orth > 1.e-8:
        raise ValueError(f"Projection failed: {max_orth=} {max_pythagoras=}")
    return terms, np.stack(energies), matrices, max_orth, max_pythagoras

def reweight(matrices, genes, raw_shape, count):
    """Shared global node counts; re-estimate the parent projection on each weighted block."""
    draws = np.random.default_rng(SEED).multinomial(len(genes), np.full(len(genes),1/len(genes)), size=count)
    cols = int(np.prod(raw_shape))
    totals = np.zeros((count,cols))
    mains = np.zeros_like(totals)
    masses = np.zeros(count)
    for localgenes, adj, response in matrices:
        loc = np.searchsorted(genes,localgenes)
        squares = response**2
        for start in range(0,count,32):
            idx = slice(start,min(start+32,count))
            w = np.ascontiguousarray(draws[idx][:,loc].T, dtype=float)
            deg = adj @ w
            masses[idx] += (w*deg).sum(axis=0)/2.
            totals[idx] += ((squares @ w)*w[None,:,:]).sum(axis=1).T/2.
            weighted_response = response @ w
            for j in range(w.shape[1]):
                keep = (w[:,j]>0) & (deg[:,j]>0)
                if not keep.any():
                    continue
                weights = w[keep,j]
                gram = adj[np.ix_(keep,keep)] * weights[:,None] * weights[None,:]
                gram.flat[::len(weights)+1] += weights * deg[keep,j]
                rhs = weighted_response[:,keep,j].T * weights[:,None]
                try:
                    beta = solve(gram, rhs, assume_a="pos", check_finite=False)
                except LinAlgError:
                    beta = lstsq(gram, rhs, check_finite=False)[0]
                mains[start+j] += (rhs*beta).sum(axis=0)
    if np.min(masses)<=0:
        raise ValueError("Empty weighted evaluation graph")
    totals /= masses[:,None]
    mains /= masses[:,None]
    residuals = totals-mains
    if residuals.min() < -1e-12:
        raise ValueError("Negative weighted residual energy")
    return np.stack([totals,mains,residuals], axis=-1).reshape(count,*raw_shape,3)

def effects(values):
    # ... x coverage x map x direction x arm x component
    real = values[...,0,:,:,:]
    perm = values[...,1:,:,:,:].mean(axis=-4)
    r_ind, r_sync = real[...,0,:], real[...,1,:]
    p_ind, p_sync = perm[...,0,:], perm[...,1,:]
    return {
        "rna_gain_synchronous":p_sync-r_sync, "rna_gain_independent":p_ind-r_ind,
        "correspondence_gain_real":r_ind-r_sync, "correspondence_gain_permutation_mean":p_ind-p_sync,
        "real_minus_permuted_correspondence_gain":(r_ind-r_sync)-(p_ind-p_sync),
    }

def effects_percent(values):
    real, perm = values[...,0,:,:,:], values[...,1:,:,:,:].mean(axis=-4)
    field = effects(values)
    out = {}
    for name, den in [("rna_gain_synchronous",perm[...,1,:]),("rna_gain_independent",perm[...,0,:]),
                      ("correspondence_gain_real",real[...,0,:]),("correspondence_gain_permutation_mean",perm[...,0,:])]:
        out[name] = 100*field[name]/den
    return out

def table_values(vals, blocks=None):
    rows = []
    for c,cname in enumerate(REGIMES):
        for m,mname in enumerate(MAPS+["permutation_mean"]):
            for d in [1,2]:
                for k,comp in enumerate(COMPONENTS):
                    mses = vals[c,m,d-1,:,k] if m<len(MAPS) else vals[c,1:,d-1,:,k].mean(axis=0)
                    ind, sync = mses
                    rows.append({"block":blocks,"coverage":cname,"map":mname,"input_rep":d,"target_rep":3-d,
                                 "component":comp,"mse_independent":ind,"mse_synchronous":sync,
                                 "correspondence_gain":ind-sync,"relative_reduction_pct":100*(ind-sync)/ind})
    return rows

def save(frame,path):
    frame.to_csv(path,index=False,sep="\t",float_format="%.15g")

def replay(archive,out,count):
    out.mkdir(parents=True,exist_ok=True)
    with np.load(archive, allow_pickle=False) as f:
        pred = f["predictions"]
        y = f["target"]
        fr = pd.DataFrame({k:f[k] for k in ID_COLS+["outer_block"]})
        expected_fields = {"regimes":REGIMES,"mapping":MAPS,"arms":ARMS,"input_rep":[1,2],"target_rep":[2,1]}
        if any(f[k].tolist()!=expected for k,expected in expected_fields.items()):
            raise ValueError("Unexpected axes")
    if pred.shape!=(len(fr),2,6,2,2) or y.shape!=(len(fr),2) or not np.isfinite(pred).all() or not np.isfinite(y).all():
        raise ValueError("Invalid prediction or measurement tensor")
    graph = fr[["hgnc_a","hgnc_b"]].to_numpy(dtype=str)
    genes = np.unique(graph)
    block = fr.outer_block.to_numpy()
    blocks = np.unique(block)
    if len(genes)!=178 or len(blocks)!=3 or sum(len(np.unique(graph[block==b])) for b in blocks)!=len(genes):
        raise ValueError("Expected three disjoint target gene groups covering 178 parents")
    if fr.pair_id.duplicated().any() or fr.row_id.duplicated().any() or np.any(graph[:,0]==graph[:,1]):
        raise ValueError("Repeated pair, parent or row")
    raw = y[:,None,None,:,None] - pred
    terms, bloc, mats, orth, deviation = prepare_projection(raw,block,graph)
    vals = terms.mean(axis=0)
    np.testing.assert_allclose(vals[...,0],(raw**2).mean(axis=0),rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(vals,np.average(bloc,axis=0,weights=[np.sum(block==b) for b in blocks]),rtol=1e-12)
    draws = reweight(mats,genes,raw.shape[1:],count) if count else None
    save(pd.DataFrame(table_values(vals)).drop(columns="block"),out/"mapping_mse.tsv")
    blocktable = [row for i,b in enumerate(blocks) for row in table_values(bloc[i],int(b))]
    save(pd.DataFrame(blocktable),out/"block_mse.tsv")
    metrics = effects(vals)
    pct = effects_percent(vals)
    weights = effects(draws) if count else {}
    rows=[]
    for key,v in metrics.items():
        for d in [1,2]:
            for k,comp in enumerate(COMPONENTS):
                for c,cname in enumerate(REGIMES+["unseen_minus_seen"]):
                    est = v[c,d-1,k] if c<2 else v[1,d-1,k]-v[0,d-1,k]
                    row = dict(coverage=cname,input_rep=d,target_rep=3-d,component=comp,contrast=key,estimate=est)
                    if c<2 and key in pct:
                        row["relative_reduction_pct"]=pct[key][c,d-1,k]
                    if count:
                        boot = weights[key]
                        b = boot[:,c,d-1,k] if c<2 else boot[:,1,d-1,k]-boot[:,0,d-1,k]
                        row["node_q025"],row["node_q975"] = np.quantile(b,[.025,.975])
                    rows.append(row)
    save(pd.DataFrame(rows),out/"paired_effects.tsv")
    # Average five LOSSES over separate full fits. Loss of mean predictions would estimate an ensemble.
    pairframes=[]
    pvals=effects(terms)
    for c,cname in enumerate(REGIMES):
        for d in [1,2]:
            frame=fr.copy()
            frame["coverage"]=cname
            frame["input_rep"]=d
            frame["target_rep"]=3-d
            frame["observed"]=y[:,d-1]
            for a,arm in enumerate(ARMS):
                frame["prediction_real_"+arm]=pred[:,c,0,d-1,a]
                for k in [0,2]:
                    frame[f"{COMPONENTS[k]}_se_real_{arm}"]=terms[:,c,0,d-1,a,k]
                    frame[f"{COMPONENTS[k]}_se_mean_permutations_{arm}"]=terms[:,c,1:,d-1,a,k].mean(axis=1)
            for key,pv in pvals.items():
                for k in [0,2]:
                    frame[f"{key}_{COMPONENTS[k]}"]=pv[:,c,d-1,k]
            pairframes.append(frame)
    led = pd.concat(pairframes, ignore_index=True)
    led.to_csv(out/"paired_ledger.tsv.gz",index=False,sep="\t",float_format="%.15g",compression={"method":"gzip","mtime":0})
    maxerr=0.
    for c,cname in enumerate(REGIMES):
        for d in [1,2]:
            g = led[(led.coverage==cname) & (led.input_rep==d)]
            for key,v in metrics.items():
                for k in [0,2]:
                    maxerr=max(maxerr,abs(g[f"{key}_{COMPONENTS[k]}"].mean()-v[c,d-1,k]))
    if maxerr>1e-12:
        raise ValueError(f"Pair ledger mismatch {maxerr}")
    report={"scoring_unit":"same held-out pair, pooled once per direction","directions":[[1,2],[2,1]],
            "coverage":REGIMES,"mapping":MAPS,"n_pairs":len(fr),"n_parents":len(genes),
            "block_pair_counts":[int(np.sum(block==b)) for b in blocks],
            "node_draws":count,"node_seed":SEED,"archive_sha256":digest(archive),
            "max_orthogonality_error":orth,"max_projection_energy_error":deviation,"max_ledger_reconciliation_error":maxerr}
    (out/"scoring_receipt.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="task",required=True)
    c=sub.add_parser("collect")
    c.add_argument("--prepared",type=Path,required=True)
    c.add_argument("--fits",type=Path,required=True)
    c.add_argument("--targets",type=Path,help="Upstream official scoring key CSV; independent of fit input.")
    c.add_argument("--out",type=Path,required=True)
    r=sub.add_parser("replay")
    r.add_argument("--archive",type=Path,required=True)
    r.add_argument("--out",type=Path,required=True)
    r.add_argument("--draws",type=int,default=2000)
    args=cli.parse_args()
    with threadpool_limits(limits=1):
        if args.task=="collect":
            collect(args.prepared,args.fits,args.out,args.targets)
        else:
            replay(args.archive,args.out,args.draws)
