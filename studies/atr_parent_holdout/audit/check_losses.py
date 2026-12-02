"""Cross-check authored score table using the original ATR study scoring ledger, direct QR and pair-count pooling."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import qr
from threadpoolctl import threadpool_limits


def run(original_ledger, archive, table):
    data=pd.read_csv(original_ledger, usecols=["row_id","input_rep","target_rep","observed"]).drop_duplicates()
    assert data[["row_id","input_rep"]].duplicated().sum()==0
    assert (data.input_rep + data.target_rep == 3).all() and set(data.input_rep) == {1,2}
    lookup=data.set_index(["row_id","input_rep"])
    ref=pd.read_csv(table,sep="\t").set_index(["coverage","map","input_rep","component"])
    with np.load(archive,allow_pickle=False) as z:
        parents=np.column_stack((z["hgnc_a"],z["hgnc_b"]))
        q=z["row_id"]
        expected=np.array([[lookup.loc[(i,r),"observed"] for r in (1,2)] for i in q])
        discrepancy_y=float(np.max(abs(expected-z["target"])))
        assert discrepancy_y<1e-14
        y=z["target"]
        forecast=z["predictions"]
        regimes=z["regimes"].tolist(); mappings=z["mapping"].tolist()
        blocks=z["outer_block"]
    n=len(q)
    raw=y[:,None,None,:,None]-forecast
    res=np.zeros_like(raw)
    for b in np.unique(blocks):
        take=blocks==b
        ids,ij=np.unique(parents[take],return_inverse=True)
        incidence=np.zeros((sum(take),len(ids)))
        np.add.at(incidence,(np.repeat(np.arange(sum(take)),2),ij.reshape(-1)),1.)
        Q,R=qr(incidence,mode="economic")
        assert min(abs(np.diag(R)))>1e-9
        err=raw[take].reshape(sum(take),-1)
        res[take]=(err-Q@(Q.T@err)).reshape(res[take].shape)
    max_diff=0.
    count=0
    for key,err in [("total",raw),("combination",res),("parent",raw-res)]:
        val=np.mean(err**2,axis=0)
        for j,regime in enumerate(regimes):
            for k,m in enumerate([*mappings,"permutation_mean"]):
                for d in [1,2]:
                    mse=val[j,k,d-1] if k<len(mappings) else np.mean(val[j,1:,d-1],axis=0)
                    expected=ref.loc[(regime,m,d,key),["mse_independent","mse_synchronous"]].to_numpy(float)
                    max_diff=max(max_diff,float(np.max(abs(mse-expected))))
                    count+=len(expected)
    assert max_diff<1e-12
    return dict(upstream_target_max_abs_difference=discrepancy_y,n_pairs=n,scalars_checked=count,reference_solver="Independent QR on each block",max_error_against_authored_loss_table=max_diff)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for arg in ["observed","archive","table","output"]:
        p.add_argument("--"+arg,type=Path,required=True)
    a=p.parse_args()
    with threadpool_limits(limits=1):
        result=run(a.observed,a.archive,a.table)
    a.output.write_text(json.dumps(result,indent=2)+"\n")
    print(result)
