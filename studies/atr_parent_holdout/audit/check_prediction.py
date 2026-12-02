"""Rebuild selected predictions from training rows only, without reading any query target."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import linalg
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits


def rebuild(prepared, fits, maps_path, split, map_name, rep):
    spec=json.loads((prepared/"protocol/splits"/(split+".json")).read_text())
    lookup=pd.read_csv(prepared/"data/eligible_features.csv").set_index("row_id",drop=False)
    specmod=importlib.util.spec_from_file_location("reference_core",prepared/"code/atr_core.py")
    core=importlib.util.module_from_spec(specmod)
    specmod.loader.exec_module(core)
    q=spec["outer_test"][::max(len(spec["outer_test"])//11,1)][:11]
    ii=spec["outer_train"]
    rows=lookup.loc[ii+q].reset_index(drop=True)
    n=len(ii)
    original=rows.copy()
    df=pd.read_csv(maps_path)
    m=df[df.mapping_id==map_name].set_index("recipient_hgnc").donor_hgnc.to_dict()
    rows=rows.assign(hgnc_a=rows.hgnc_a.map(m),hgnc_b=rows.hgnc_b.map(m))
    b=core.FeatureBank(prepared/"data",rows,np.arange(n),rep,seed=spec["landmark_seed"])
    p=fits/map_name/f"{split}_D{rep}_Y{3-rep}"
    config=json.loads((p/"selected.json").read_text())
    preds=pd.read_csv(p/"predictions.csv.gz",float_precision="round_trip").set_index("row_id").loc[q]
    y=pd.read_csv(prepared/"protocol/training_labels"/(split+".csv")).set_index("row_id").loc[ii,f"rep{3-rep}_target"].to_numpy()
    assert np.isfinite(y).all() and preds.pair_id.tolist()==original.pair_id.iloc[n:].tolist()
    ds=[b.distance("E",64),b.distance("D")]
    errs={}
    for arm in ("sync","independent"):
        cfg=config[arm]
        w=[cfg["we"],cfg["wd"]]
        def get_kernel(idx):
            es,dswap=[(np.exp(-a*src[0][idx]),np.exp(-a*src[1][idx])) for a,src in zip(w,ds)]
            ed,dd=[np.exp(-a*src[2][:n]) for a,src in zip(w,ds)]
            if arm=="sync":
                return (es[0]*dswap[0]+es[1]*dswap[1])*.5/float(np.mean((1+ed*dd)*.5))
            return ((es[0]+es[1])*(dswap[0]+dswap[1]))*.25/float(np.mean((1+ed)*(1+dd)*.25))
        land=get_kernel(b.land).astype(float)
        ev,rot=linalg.eigh((land+land.T)*.5,check_finite=False)
        keep=ev>max(float(ev[-1])*1.e-8,1e-10)
        basis=rot[:,keep]/np.sqrt(ev[keep])
        x=get_kernel(slice(0,n)).astype(float)@basis
        xmean=x.mean(axis=0)
        x-=xmean
        gram=x.T@x
        gram.flat[::gram.shape[0]+1]+=cfg["alpha"]
        coef=linalg.cho_solve(linalg.cho_factor(gram),x.T@(y-y.mean()))
        pred=(get_kernel(slice(n,None)).astype(float)@basis-xmean)@coef+y.mean()
        errs[arm]=float(np.max(abs(pred-preds["pred_"+arm].to_numpy())))
        assert errs[arm]<1e-7, (arm,errs[arm])
    return dict(split=split,mapping=map_name,input_rep=rep,target_rep=3-rep,query_ids=q,query_target_values_read=False,max_abs=errs)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("prepared","fits","maps","output"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--split",default="b0_unseen"); p.add_argument("--mapping",default="real"); p.add_argument("--rep",type=int,default=1)
    a=p.parse_args()
    with threadpool_limits(limits=1):
        result=rebuild(a.prepared,a.fits,a.maps,a.split,a.mapping,a.rep)
    a.output.write_text(json.dumps(result,indent=2)+"\n")
    print(result)
