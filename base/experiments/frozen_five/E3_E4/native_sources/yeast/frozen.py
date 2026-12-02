"""Replay the original fixed-coefficient donor audits and measured reference tasks."""
import json,sys,tempfile
from pathlib import Path
import pandas as pd
base=Path(sys.argv[1]).resolve()
out=Path(sys.argv[2]).resolve();out.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(base/'studies/v38'))
import verify
from compact_io import hydrate_core,hydrate_upstream
with tempfile.TemporaryDirectory() as tmp:
    audit=verify.load_original('frozen_v42_audit',base/'studies/v38/original_verifier_v39.py')
    audit.CORE=hydrate_core(tmp,base)
    verify.UPSTREAM=hydrate_upstream(tmp)
    case = sys.argv[3]
    if case == "e3":
        verify.rebuild_donor_cache(audit)
        known = audit.CORE / "jonikas_background/results/known21_reference_scores.csv"
        pd.read_csv(known).to_csv(out / "donor_known21.csv.gz", index=False,
                                  compression={"method": "gzip", "mtime": 0})
        result = {"donors": audit.donors(out)}
    elif case == "e4":
        result = {"real_attempts": audit.real_attempts(out)}
        for key, path in (("386","real386/evaluation/primary_all_pairs.csv"),
                          ("23","real23/model_development/PRIMARY_continuous_AJ_all23_frozen_predictions.csv")):
            pd.read_csv(audit.CORE / path).to_csv(out / f"lock_{key}_ledger.csv.gz", index=False,
                                                 compression={"method": "gzip", "mtime": 0})
    else:
        raise ValueError(case)
    (out/"summary.json").write_text(json.dumps(result,indent=2,default=audit.native)+"\n")
