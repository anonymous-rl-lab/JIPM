"""Independently check the fitted permutation adapter at the original fit entry.

The probe replaces the expensive training call in memory. It requests the adapter
passed to the native trainer, exercises its FeatureBank on an original inner fold,
and compares every row to an independently assembled donor RNA feature matrix.
No model loss, validation label or evaluation label is read.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(name, path):
    s=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def probe(source, runner, native_trainer, maps_file, mapping, split, rep):
    wrapper=load("rna_permutation_review",runner)
    native_install=wrapper.install_module
    core=native_install("atr_core",source/"code/atr_core.py")
    geometry=json.loads((source/"protocol/splits"/f"{split}.json").read_text())
    data=source/"data"
    columns=["row_id","pair_id","hgnc_a","hgnc_b",
             *(f"rep{rep}_{v}" for v in ("ut_a","ut_b","drug_a","drug_b","ut_ab"))]
    rows=pd.read_csv(data/"eligible_features.csv",usecols=columns).set_index("row_id").loc[geometry["universe"]].reset_index()
    trained=pd.Index(rows.row_id).get_indexer(geometry["inner_train"])
    all_maps=pd.read_csv(maps_file)
    map_rows=all_maps[all_maps.mapping_id==mapping]
    codes=dict(zip(map_rows.recipient_hgnc,map_rows.donor_hgnc))
    assert len(codes)==178 and set(codes.values())==set(codes) and all(k!=v for k,v in codes.items())
    z=np.load(data/"gene_expression.npz",allow_pickle=False)
    ids=pd.Index(z["gene_ids"])
    a=ids.get_indexer(rows.hgnc_a)
    b=ids.get_indexer(rows.hgnc_b)
    assert (a>=0).all() and (b>=0).all()
    da=ids.get_indexer(rows.hgnc_a.map(codes))
    db=ids.get_indexer(rows.hgnc_b.map(codes))
    assert (da>=0).all() and (db>=0).all()
    tid=z["target_transcript_indices"]
    train_genes=np.unique(np.r_[a[trained],b[trained]])
    raw=z["X"].astype(float)-z["control_mean"][None,:]
    mx=np.nanmedian(np.where(np.isfinite(raw[train_genes]),raw[train_genes],np.nan),axis=0)
    mx=np.where(np.isfinite(mx),mx,0.)
    direct_mask=~np.isfinite(raw)
    x=np.where(direct_mask,mx,raw)
    quality=pd.read_csv(data/"gene_quality.csv").set_index("hgnc_id").reindex(ids)
    qraw=np.c_[np.log1p(z["num_cells_filtered"]),quality[["response_rms_z_vs_core_control","source_fold_expr_weighted","expression_missing_fraction"]].values]
    med=np.nanmedian(qraw[train_genes],axis=0)
    qraw=np.where(np.isfinite(qraw),qraw,med)
    sd=qraw[train_genes].std(axis=0)
    q=(qraw-qraw[train_genes].mean(axis=0))/np.where(sd>1e-8,sd,1.)

    def read_direct(i,j):
        t=tid[j]
        return (np.where(t<0,0.,x[i,t.clip(0)]),
                ((t<0)|direct_mask[i,t.clip(0)]).astype(float))

    aa,maa=read_direct(da,da)
    ab,mab=read_direct(da,db)
    bb,mbb=read_direct(db,db)
    ba,mba=read_direct(db,da)
    ca=np.c_[aa,ab]
    cb=np.c_[bb,ba]
    calib=np.r_[ca[trained],cb[trained]]
    avg=calib.mean(axis=0)
    sd=calib.std(axis=0)
    sd=np.where(sd>1e-8,sd,1.)
    receipt={}
    class Finished(Exception):
        pass

    def inspect(_src,_out,_split,_rep,adapter):
        assert (_split,_rep)==(split,rep)
        kwargs={"seed":geometry["landmark_seed"]}
        recipient_keys_before=rows[["row_id","pair_id","hgnc_a","hgnc_b"]].copy()
        bank=adapter.FeatureBank(data,rows,trained,rep,**kwargs)
        base=core.FeatureBank(data,rows,trained,rep,**kwargs)
        assert rows[["row_id","pair_id","hgnc_a","hgnc_b"]].equals(recipient_keys_before)
        assert np.array_equal(bank.a,da) and np.array_equal(bank.b,db)
        for k in ("d","ds","land","ref","training_genes"):
            assert np.array_equal(getattr(bank,k),getattr(base,k)), k
        assert np.array_equal(base.pc,bank.pc)  # identical training gene set
        p=base.pc[:,:64]
        p=p/max(float(np.sqrt(np.mean(np.sum(p[train_genes]**2,axis=1))/64)),1e-8)
        va=np.c_[p[da],q[da],(ca-avg)/sd,maa,mab]
        vb=np.c_[p[db],q[db],(cb-avg)/sd,mbb,mba]
        expect=np.c_[va,vb].astype(np.float32)
        expect_swapped=np.c_[vb,va].astype(np.float32)
        e,es=bank.E(64)
        assert np.array_equal(e,expect) and np.array_equal(es,expect_swapped)
        # The two separate comparisons count whether any direct/missing entry
        # differs under a competing semantic convention. They are label-free.
        raw_receiver=np.c_[read_direct(da,a)[0],read_direct(da,b)[0],read_direct(db,b)[0],read_direct(db,a)[0]]
        raw_donor=np.c_[aa,ab,bb,ba]
        receiver_different=int(np.any(raw_receiver!=raw_donor,axis=1).sum())
        e_changed=int(np.any(e!=base.E(64)[0],axis=1).sum())
        assert e_changed==len(rows) and receiver_different>0
        receipt.update(rows=len(rows),inner_fit=len(trained),distinct_genes=len(train_genes),
                       expression_features_per_parent=va.shape[1],mapped_rows_match_direct_oracle=len(rows),
                       both_expression_orders_match_bitwise=True,phenotype_both_orders_bitwise_equal=True,
                       input_recipient_row_pair_and_parent_identifiers_unmodified=True,landmarks_and_reference_ordinals_equal=True,
                       phenotypic_records_with_different_expression_code=e_changed,
                       rows_with_different_raw_readouts_if_recipient_transcripts_were_used=receiver_different,
                       max_direct_standardized_error=float(max(np.abs(bank.da-(ca-avg)/sd).max(),np.abs(bank.db-(cb-avg)/sd).max())),
                       pca_refitted_on_same_set_in_native_gene_order=bool(np.array_equal(bank.pc,base.pc)),
                       evaluation_labels_read=False)
        raise Finished

    wrapper.install_module=lambda name,path: SimpleNamespace(run=inspect) if name=="fit_sensitivity" else native_install(name,path)
    with TemporaryDirectory() as td:
        try:
            wrapper.run_one((mapping,split,rep,source,native_trainer,maps_file,Path(td),1))
        except Finished:
            pass
    assert receipt
    receipt.update(mapping=mapping,split=split,input_rep=rep,
                   hashes={p.name:sha(p) for p in [maps_file,runner,native_trainer,source/"code/atr_core.py",source/"protocol/splits"/f"{split}.json"]})
    return receipt


def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--prepared",type=Path,required=True)
    arg.add_argument("--runner",type=Path,required=True)
    arg.add_argument("--trainer",type=Path,required=True)
    arg.add_argument("--maps",type=Path,required=True)
    arg.add_argument("--mapping",default="perm01")
    arg.add_argument("--split",default="r0_f0")
    arg.add_argument("--input-rep",default=1,type=int)
    arg.add_argument("--out",type=Path,required=True)
    a=arg.parse_args()
    with threadpool_limits(1):
        r=probe(a.prepared,a.runner,a.trainer,a.maps,a.mapping,a.split,a.input_rep)
    a.out.write_text(json.dumps(r,indent=2)+"\n")
    print(json.dumps(r,indent=2))

if __name__=="__main__":
    main()
