"""Decompose the original four-arm gain by exact layout of both ranked records.

All comparisons use archived out-of-fold scores. No regression is fitted here.
"""
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
INPUT = BASE / "inputs"
fields = ["with_P_SH_d", "with_P_SMH_d", "without_P_SH_d", "without_P_SMH_d"]


def get_jonikas():
    frame = pd.read_csv(INPUT/"jonikas_predictions.csv", float_precision="round_trip")
    raw = pd.read_csv(INPUT/"jonikas_features.csv")
    keys = ["a", "b", "pair", "label"]
    assert frame[keys].equals(raw[keys])
    enc = np.load(INPUT/"jonikas_encoded.npz")
    coords = [8, 9, 12]
    block = enc["xd"][:, coords]
    assert np.array_equal(block, enc["xdr"][:, coords])
    frame["layout"] = np.unique(block, axis=0, return_inverse=True)[1]
    assert frame.groupby("pair").layout.nunique().eq(1).all()
    known = frame.groupby("pair").label.transform("max").gt(0)
    return frame, frame[known]


def get_biochem():
    frame = pd.read_csv(INPUT/"biochemical47.csv", float_precision="round_trip")
    margin = np.where(frame.y.eq(1), 1, -1)
    pos = pd.DataFrame(dict(pair=frame.pair_id,layout=frame.n_query_array_layouts,label=1))
    pos[fields] = frame[["P_SH","P_SMH","SH","SMH"]].to_numpy() * margin[:,None]
    neg = pos.assign(label=0)
    neg[fields] *= -1
    return pd.concat([pos, neg], ignore_index=True)


def summarize(name, frame, secondary=False):
    pos,neg = frame[frame.label.eq(1)], frame[frame.label.eq(0)]
    def same(field):
        return pos[field].to_numpy()[:,None] == neg[field].to_numpy()[None,:]
    equal,own = same("layout"),same("pair")
    assert not np.any(own & ~equal)
    comparisons = {}
    for key in fields:
        d = pos[key].to_numpy()[:,None] - neg[key].to_numpy()[None,:]
        comparisons[key] = (d>0).astype(float) + .5*(d==0)
    stats = []
    scopes = [("all",np.ones_like(own)),("same_pair",own),
              ("different_pairs_same_layout",equal & ~own),
              ("different_pairs_different_layout",~equal)]
    if secondary:
        p_ids = pos.pair.str.split("|",regex=False,expand=True).to_numpy()
        n_ids = neg.pair.str.split("|",regex=False,expand=True).to_numpy()
        disjoint = np.ones_like(own)
        for i in (0, 1):
            for j in (0, 1):
                disjoint &= p_ids[:, i, None] != n_ids[None, :, j]
        scopes += [("disjoint_genes_same_layout", equal & disjoint)]
    for scope,mask in scopes:
        c = {k: x[mask].sum() for k,x in comparisons.items()}
        gain_p = c[fields[1]] - c[fields[0]]
        gain_no_p = c[fields[3]] - c[fields[2]]
        net = gain_p - gain_no_p
        stats.append(dict(panel=name,scope=scope,n_comparisons=int(mask.sum()),
                      with_expression_net=gain_p,without_expression_net=gain_no_p,
                      net_four_arm=net,G=net/mask.sum()))
    assert sum(row["net_four_arm"] for row in stats[1:4]) == stats[0]["net_four_arm"]
    assert sum(row["n_comparisons"] for row in stats[1:4]) == stats[0]["n_comparisons"]
    return stats


if __name__ == "__main__":
    all_records, annotated = get_jonikas()
    frames = [("Jonikas_all",all_records),("Jonikas_annotated",annotated),("Biochemical47",get_biochem())]
    out = pd.DataFrame([r for name,frame in frames for r in summarize(name,frame)])
    for name,expected in [("Jonikas_all",.189504),("Jonikas_annotated",.149660),("Biochemical47",0)]:
        assert abs(out[(out.panel==name)&(out.scope=="all")].G.item()-expected) < 1e-6
    out.to_csv(BASE/"layout_concordance.csv",index=False)
    print(out.to_string(index=False))
    extra = pd.DataFrame([r for name,f in frames for r in summarize(name,f,secondary=True)
                          if r["scope"]=="disjoint_genes_same_layout"])
    extra.to_csv(BASE/"disjoint_gene_pairs.csv",index=False)
    sensitivity = []
    for name, f in frames:
        ab = f.pair.str.split("|",regex=False,expand=True)
        genes = sorted(set(ab[0]) | set(ab[1]))
        for gene in genes:
            kept = f.loc[~ab.eq(gene).any(axis=1)]
            r = next(d for d in summarize(name,kept) if d["scope"]=="different_pairs_same_layout")
            sensitivity.append(dict(removed_gene=gene, **r))
    gene_out = pd.DataFrame(sensitivity)
    gene_out.to_csv(BASE/"one_gene_removed.csv",index=False)
    print(extra.to_string(index=False))
    print(gene_out.groupby("panel").G.agg(["size","min","max"]))
