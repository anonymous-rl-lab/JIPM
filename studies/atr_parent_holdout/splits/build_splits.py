"""Build paired RNA-quality-balanced ATR exposure splits without reading outcomes."""
import argparse
from pathlib import Path
from itertools import combinations
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


SEED = 2026113019
QCOLS = ["num_cells_filtered", "response_rms_z_vs_core_control", "source_fold_expr_weighted", "expression_missing_fraction"]
FIELDS = ["log_cells", "response_rms", "source_fold_expr", "expression_missing_fraction"]
CANDIDATES = 4096


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def groups(pool, sizes, scores, rng, fixed=None):
    """Choose a balanced partition using genome-wide SD units of recorded QC.

    Optimize worst, then mean imbalance jointly across actual and substitute
    QC, with extra weight on genuine QC. Outcome files never enter this search.
    """
    best = (np.inf, [])
    for _ in range(CANDIDATES // 128):
        ranks = rng.random((128, len(pool))).argsort(axis=1)
        samples = np.asarray(pool)[ranks]
        parts = np.split(samples, np.cumsum(sizes)[:-1], axis=1)
        evaluated = parts if fixed is None else parts[:1]
        mu = np.stack([scores[x].mean(axis=1) for x in evaluated], axis=1)
        if fixed is not None:
            mu = np.concatenate([mu, np.broadcast_to(scores[fixed].mean(axis=0), (128,1,scores.shape[1]))],axis=1)
        dif = mu.max(1) - mu.min(1)
        loss = dif.max(1) + dif[:,:len(QCOLS)].max(1) + dif.mean(1)
        k = int(loss.argmin())
        if loss[k] < best[0]:
            best = float(loss[k]), [sorted(x[k].tolist()) for x in parts]
    return best[1]


def paired(a, b, qc):
    ri, ci = linear_sum_assignment(cdist(qc[a], qc[b], metric="sqeuclidean"))
    return {a[i]:b[j] for i,j in zip(ri,ci)}


def node_set(ids, edges):
    return {g for r in ids for g in edges[r]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--maps", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    audit = args.out / "splits"
    split_dir = args.out / "prepared/protocol/splits"
    audit.mkdir(exist_ok=True, parents=True)
    split_dir.mkdir(exist_ok=True, parents=True)
    original = args.source / "protocol/splits/r0_f0.json"
    universe = json.loads(original.read_text())["universe"]
    feature_path = args.source/"data/eligible_features.csv"
    f = pd.read_csv(feature_path, usecols=["row_id","hgnc_a","hgnc_b"]).set_index("row_id").loc[universe]
    genes = sorted(set(f.hgnc_a)|set(f.hgnc_b))
    assert len(genes)==178 and len(f)==15750
    gidx = {g:i for i,g in enumerate(genes)}
    rid = {tuple(sorted((gidx[a],gidx[b]))):int(r) for r,a,b in f.itertuples()}
    edges = {r:e for e,r in rid.items()}
    assert len(rid)==len(f)
    quality_path = args.source/"data/gene_quality.csv"
    qual = pd.read_csv(quality_path,usecols=["hgnc_id",*QCOLS]).set_index("hgnc_id").loc[genes]
    qa = qual.to_numpy(float,copy=True)
    qa[:,0] = np.log1p(qa[:,0])
    qa = np.where(np.isfinite(qa), qa, np.nanmedian(qa,axis=0))
    sd = qa.std(axis=0)
    z = (qa-qa.mean(axis=0))/np.where(sd>0,sd,1)
    maps = pd.read_csv(args.maps)
    map_names = ["real", *sorted(set(maps.mapping_id)-{"real"})]
    assert len(map_names)==6
    bank=[]
    for name in map_names:
        mp = maps[maps.mapping_id.eq(name)].set_index("recipient_hgnc").donor_hgnc
        indices = [gidx[mp[g]] for g in genes]
        assert len(set(indices))==len(genes)
        bank.append(z[indices])
    scores = np.hstack(bank)
    rng = np.random.default_rng(SEED)
    blocks = groups(list(range(len(genes))),[59,59,60],scores,rng)
    allrows = set()
    report, roles, balance, allfiles = [], [], [], []
    for b,T in enumerate(blocks):
        complement=sorted(set(range(len(genes)))-set(T))
        S,C=groups(complement,[len(T),len(complement)-len(T)],scores,rng,fixed=T)
        match=paired(T,S,z)
        nval=len(C)//3
        V,U,_=groups(C,[nval,nval,len(C)-2*nval],scores,rng)
        inner_match=paired(V,U,z)
        cm={g:g for g in C}
        cm.update(inner_match)
        cm.update({v:k for k,v in inner_match.items()})
        outer_map={**match,**{g:g for g in C}}
        inner_map={**match,**cm}
        def key(a,b):
            return tuple(sorted((a,b)))
        def exists(e):
            return e in rid
        test=sorted(rid[e] for e in combinations(T,2) if exists(e))
        assert not allrows.intersection(test)
        allrows.update(test)
        candidate=[key(t,c) for t in T for c in C] + list(combinations(C,2))
        paired_edges = [(key(a,b),key(outer_map[a],outer_map[b])) for a,b in candidate]
        paired_edges = sorted([(u,v) for u,v in paired_edges if exists(u) and exists(v)],key=lambda x:rid[x[0]])
        outer_w = [rid[u] for u,v in paired_edges]
        outer_c = [rid[v] for u,v in paired_edges]
        assert len(outer_w)==len(set(outer_w))==len(set(outer_c))
        Uset,Vset=set(U),set(V)
        val = sorted(rid[e] for e in combinations(V,2) if exists(e))
        assert set(val)<=set(outer_w)&set(outer_c)
        valid_c = set(outer_c)
        inner_w,inner_c=[],[]
        for (a,bg),_ in paired_edges:
            if a in Uset or bg in Uset or (a in Vset and bg in Vset):
                continue
            mapped = key(inner_map[a],inner_map[bg])
            if exists(mapped) and rid[mapped] in valid_c:
                inner_w.append(rid[key(a,bg)])
                inner_c.append(rid[mapped])
        for cond,outer,inner in [("seen",outer_w,inner_w),("unseen",outer_c,inner_c)]:
            name=f"b{b}_{cond}"
            nodes=node_set(outer,edges)
            inodes=node_set(inner,edges)
            assert len(inodes)>=65 and len(nodes)>=65
            assert len(set(T)&nodes)==(len(T) if cond=="seen" else 0)
            assert len(set(V)&inodes)==(len(V) if cond=="seen" else 0)
            assert not set(test)&set(outer) and not set(val)&set(inner)
            buffer=sorted(set(outer)-set(inner)-set(val))
            spec={"name":name,"repeat":0,"fold":b,"kind":"paired_parent_coverage",
                  "universe":outer+test,"inner_train":inner,"inner_dev":val,"inner_buffer":buffer,
                  "outer_train":outer,"outer_test":test,"outer_split_seed":SEED,
                  "inner_split_seed":SEED,"landmark_seed":20280000+b}
            path=split_dir/f"{name}.json"
            write_json(path,spec)
            allfiles.append(path)
            report.append(dict(split=name,outer_train=len(outer),outer_test=len(test),outer_train_genes=len(nodes),query_parent_count=len(T),query_parents_seen=len(nodes.intersection(T)),inner_train=len(inner),inner_dev=len(val),inner_buffer=len(buffer),inner_train_genes=len(inodes),inner_val_genes=len(V),inner_val_parents_seen=len(inodes.intersection(V)),common_outer_rows=len(set(outer_w)&set(outer_c))))
        for a in range(len(genes)):
            role="target" if a in T else "substitute" if a in S else "common"
            roles.append(dict(block=b,gene=genes[a],outer_role=role,substitute=genes[match[a]] if a in T else "",inner_role="validation" if a in V else "validation_substitute" if a in U else "",inner_substitute=genes[inner_match[a]] if a in V else ""))
        for level,left,right in [("outer_train",outer_w,outer_c),("inner_train",inner_w,inner_c)]:
            left_nodes=np.array([g for r in left for g in edges[r]])
            right_nodes=np.array([g for r in right for g in edges[r]])
            for m,qs in zip(map_names,bank):
                diff=qs[left_nodes].mean(0)-qs[right_nodes].mean(0)
                for col,d in zip(FIELDS,diff):
                    balance.append(dict(block=b,level=level,mapping=m,field=col,seen_minus_unseen_in_panel_sd=float(d)))
    for nm,rec in [("split_summary",report),("gene_roles",roles),("qc_balance",balance)]:
        file=audit/f"{nm}.tsv"; pd.DataFrame(rec).to_csv(file,sep="\t",index=False); allfiles.append(file)
    method = {
        "protocol_date":"2026-11-30","seed":SEED,"quality_fields":FIELDS,
        "population":len(f),"test_pairs":len(allrows),"test_genes":len(genes),
        "quality_design":"Select three balanced blocks from 4096 seeded partitions using only original map, fixed donor maps and RNA QC. Choose matched-size substitute pool with same search, then Hungarian-match individual roles using genuine QC. Inner common holdout and matched controls use the same partition objective.",
        "train_support":"Across warm and cold, retain only matched present edges of target-or-substitute x common, plus common x common. Other pairs outside these categories are unused. Actual pairs missing in either mapped arm are removed in both, before fitting.",
        "inner_design":"One third of common parents supply the same inner validation pairs. Cold excludes every row involving these parents; warm excludes matched substitutes, keeping validation parents with other genes. Full outer fit restores buffered rows in both arms.",
        "sd_definition":"Signed difference in paired-training endpoint-occurrence means divided by the SD among all 178 genuine genes (source RNA-QC variables after log1p of cell count).",
        "pca_min_train_genes":min(x["inner_train_genes"] for x in report),
        "input_sha256":{"eligibility_ids_source_csv":digest(feature_path),"gene_quality_csv":digest(quality_path),"mapping_csv":digest(args.maps),"original_universe_file":digest(original)},
        "split_sha256":{str(p.relative_to(args.out)):digest(p) for p in allfiles},"builder_sha256":digest(Path(__file__))
    }
    write_json(audit/"split_lock.json",method)
    print(pd.DataFrame(report).to_string(index=False))
    print("locked",len(allrows),"target pairs",digest(audit/"split_lock.json"),flush=True)


if __name__ == "__main__":
    main()
