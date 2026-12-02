"""Verify original and permuted training budgets against every saved candidate table."""
import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(source, original, permutations, mapping_file):
    we=(0.1,0.5); wd=(1.,2.,4.); alpha=(.0001,.001,.01,.1,1.,10.)
    cases=set(itertools.product(("sync","independent"),we,wd,alpha))
    maps=sorted(pd.read_csv(mapping_file).mapping_id.unique())
    assert len(maps)==6 and "real" in maps
    roots={m:original if m=="real" else permutations/m for m in maps}
    expected_source_data=pd.read_csv(source/"data/eligible_features.csv",usecols=["row_id","pair_id","hgnc_a","hgnc_b"]).set_index("row_id")
    sum_per_map={}
    expected_table_hash=sha(mapping_file)
    for name,root in roots.items():
        jobs=0; total_candidates=0; predictions=0; resolved_arm_fits=0
        selected=Counter()
        for repeat,fold,rep in itertools.product(range(2),range(5),(1,2)):
            split=f"r{repeat}_f{fold}"
            folder=root/f"{split}_D{rep}_Y{3-rep}"
            splitpath=source/"protocol/splits"/f"{split}.json"
            trainpath=source/"protocol/training_labels"/f"{split}.csv"
            data=json.loads(splitpath.read_text())
            rec=json.loads((folder/"training_complete.json").read_text())
            csv=folder/"inner_grid.csv"
            assert rec["inner_grid_sha256"]==sha(csv)
            assert rec["split_sha256"]==sha(splitpath) and rec["training_labels_sha256"]==sha(trainpath)
            assert rec["outer_labels_loaded"] is False
            assert rec["inner_fit"]["n_fit"]==10080 and rec["outer_fit"]["n_fit"]==12600
            assert rec["inner_fit"]["max_landmarks"]==rec["outer_fit"]["max_landmarks"]==1536
            g=pd.read_csv(csv)
            assert len(g)==72 and set(g[["arm","we","wd","alpha"]].itertuples(index=False,name=None))==cases
            assert np.isfinite(g.dev_mse).all()
            choices=json.loads((folder/"selected.json").read_text())
            for arm,armrows in g.groupby("arm"):
                candidates=[]
                for _,by_width in armrows.groupby(["we","wd"]):
                    possible=by_width[by_width.dev_mse <= by_width.dev_mse.min()+1e-10]
                    candidates.append(possible.sort_values("alpha").iloc[-1])
                best=min(candidates,key=lambda x:(x.dev_mse,-x.alpha,x["rank"],x.we,x.wd))
                winner=choices[arm]
                assert (best.we,best.wd,best.alpha)==(winner["we"],winner["wd"],winner["alpha"])
                selected[(arm,winner["we"],winner["wd"],winner["alpha"])]+=1
                resolved_arm_fits+=1
            pred_file=folder/"predictions.csv.gz"
            assert rec["predictions_sha256"]==sha(pred_file)
            pred=pd.read_csv(pred_file).set_index("row_id")
            assert pred.index.is_unique and pred.pair_id.is_unique
            assert np.array_equal(pred.index,np.array(data["outer_test"]))
            assert pred[["pair_id","hgnc_a","hgnc_b"]].equals(expected_source_data.loc[pred.index])
            assert np.isfinite(pred[["pred_sync","pred_independent"]]).all().all()
            if name!="real":
                mr=json.loads((folder/"map_receipt.json").read_text())
                assert mr["mapping_id"]==name and mr["mapping_table_sha256"]==expected_table_hash
                assert mr["prediction_sha256"]==rec["predictions_sha256"]
            jobs+=1; total_candidates+=len(g);predictions+=len(pred)
        sum_per_map[name]={"outer_jobs":jobs,"candidate_scores_across_both_arms":total_candidates,
                           "outer_arm_refits":resolved_arm_fits,"prediction_records_two_arms":predictions,
                           "selected_settings":{"|".join(map(str,k)):n for k,n in sorted(selected.items())}}
    return {"selection_rule_matches_every_arm_and_fold":True,"recipient_identifiers_match_source":True,
            "separate_training_and_test":True,"no_new_training":True,
            "mapping_sha256":expected_table_hash,"by_mapping":sum_per_map}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared",type=Path,required=True)
    p.add_argument("--original",type=Path,required=True)
    p.add_argument("--permutations",type=Path,required=True)
    p.add_argument("--maps",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    result=audit(args.prepared,args.original,args.permutations,args.maps)
    args.out.write_text(json.dumps(result,indent=2)+"\n")
    print(f"{sum(v['candidate_scores_across_both_arms'] for v in result['by_mapping'].values())} training-side validation scores verified")
