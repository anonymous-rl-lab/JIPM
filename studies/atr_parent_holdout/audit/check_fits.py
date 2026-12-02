"""Independently verify all sealed training receipts against row IDs and frozen gene maps."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def seq_hash(arr):
    return hashlib.sha256(json.dumps(list(map(int, arr)), separators=(",",":")).encode()).hexdigest()


def run(prepared, source, maps_path, root, original_trainer=None):
    with (source/"protocol/splits/r0_f0.json").open() as f:
        source_split=json.load(f)
    source_rows=pd.read_csv(source/"data/eligible_features.csv").set_index("row_id")
    maps_df=pd.read_csv(maps_path)
    configs=set(itertools.product(("independent","sync"),(.1,.5),(1.,2.,4.),(.0001,.001,.01,.1,1.,10.)))
    counts={"jobs":0,"grids":0,"total_predictions":0,"stages":0,"cold_genes_excluded_stages":0}
    errors={"largest_kernel_to_basis_diff":0.,"largest_ridge_residual":0.}
    original=(original_trainer or source.parent/"fit_sensitivity.py").read_text()
    local=(prepared/"code/fit_sensitivity.py").read_text()
    assert original.split("    labels_path = ",1)[1] == local.split("    labels_path = ",1)[1]
    assert original.split("    assert set(tr).isdisjoint(dv)",1)[0] == local.split("    # The gene-blocked inner split",1)[0]
    expected_source={"trainer":sha(prepared/"code/fit_sensitivity.py"),"core":sha(source/"code/atr_core.py"),"mapping":sha(maps_path)}
    for split_file in sorted((prepared/"protocol/splits").glob("*.json")):
        split=split_file.stem
        cold=split.endswith("_unseen")
        spec=json.loads(split_file.read_text())
        assert set(spec["universe"])<=set(source_split["universe"])
        rows=source_rows.loc[spec["universe"]].copy()
        query=source_rows.loc[spec["outer_test"]]
        query_genes=set(query[["hgnc_a","hgnc_b"]].to_numpy().ravel())
        for name,m in maps_df.groupby("mapping_id"):
            mapping=m.set_index("recipient_hgnc").donor_hgnc.to_dict()
            for rep in [1,2]:
                p=root/name/f"{split}_D{rep}_Y{3-rep}"
                rec=json.loads((p/"map_receipt.json").read_text())
                train_rec=json.loads((p/"training_complete.json").read_text())
                assert rec["hashes"]["split"]==sha(split_file)
                assert rec["hashes"]["labels"]==sha(prepared/"protocol/training_labels"/f"{split}.csv")
                assert all(rec["hashes"][k]==v for k,v in expected_source.items())
                assert rec["predictions_sha256"]==sha(p/"predictions.csv.gz")==train_rec["predictions_sha256"]
                assert rec["budget_per_arm"]==36 and train_rec["outer_labels_loaded"] is False
                assert rec['input_rep']==rep and rec['target_rep']==3-rep and rec["mapping"]==name
                pred=pd.read_csv(p/"predictions.csv.gz")
                assert pred.row_id.tolist()==spec["outer_test"]
                assert pred.pair_id.tolist()==query.pair_id.tolist()
                assert np.isfinite(pred[["pred_independent","pred_sync"]]).all().all()
                assert set(pred.input_rep)=={rep} and set(pred.target_rep)=={3-rep}
                assert not set(["target","outcome","observed","truth","y_true"]) & set(pred.columns)
                for stage,key in zip(rec["feature_fits"],("inner_train","outer_train"),strict=True):
                    idx=np.array(spec[key],dtype=int)
                    part=rows.loc[idx]
                    genes=set(part[["hgnc_a","hgnc_b"]].to_numpy().ravel())
                    donors=set(map(mapping.__getitem__,genes))
                    assert stage["fit_row_ids_sha256"]==seq_hash(idx)
                    assert len(genes)==len(donors)>=64
                    assert genes==set(stage["real_training_genes"]) and donors==set(stage["rna_training_donors"])
                    if cold:
                        assert genes.isdisjoint(query_genes) and donors.isdisjoint(set(map(mapping.__getitem__,query_genes)))
                        counts["cold_genes_excluded_stages"]+=1
                    else:
                        assert query_genes<=genes
                    assert set(idx).isdisjoint(query.index)
                    expected_landmarks=np.random.default_rng(spec["landmark_seed"]).permutation(idx)[:1536]
                    assert stage["n_landmarks"]==len(expected_landmarks)
                    assert stage["landmark_row_ids_sha256"]==seq_hash(expected_landmarks)
                    counts["stages"]+=1
                grid=pd.read_csv(p/"inner_grid.csv",float_precision="round_trip")
                assert len(grid)==len(configs)==72
                assert set(grid[["arm","we","wd","alpha"]].itertuples(index=False,name=None))==configs
                assert np.isfinite(grid[["dev_mse","inner_norm","rank"]].to_numpy()).all()
                chosen=json.loads((p/"selected.json").read_text())
                for arm,sub in grid.groupby("arm"):
                    choices=[]
                    for _,g in sub.groupby(["we","wd"]):
                        x=g[g.dev_mse<=g.dev_mse.min()+1e-10].sort_values("alpha").iloc[-1]
                        choices.append((x.dev_mse,-x.alpha,x["rank"],x.we,x.wd))
                    best=min(choices)
                    c=chosen[arm]
                    assert best==(c['dev_mse'],-c['alpha'],c['rank'],c['we'],c['wd'])
                    n=train_rec["outer_numerics"][arm]
                    errors["largest_kernel_to_basis_diff"]=max(errors["largest_kernel_to_basis_diff"],n["replay_error"])
                    errors["largest_ridge_residual"]=max(errors["largest_ridge_residual"],n["solver_residual"])
                counts["jobs"]+=1; counts["grids"]+=len(grid); counts["total_predictions"]+=2*len(pred)
    assert counts["jobs"]==72 and max(errors.values())<1e-7
    return dict(**counts, **errors, hashes=expected_source)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ["prepared","source","maps","fits","output"]:
        p.add_argument("--"+arg,type=Path,required=True)
    p.add_argument("--original-trainer",type=Path)
    args=p.parse_args()
    result=run(args.prepared,args.source,args.maps,args.fits,args.original_trainer)
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    print(result)
