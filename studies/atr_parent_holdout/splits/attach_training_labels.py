"""Attach only each fold's authorized training rows after verifying its split lock."""
import argparse
import json
import hashlib
from pathlib import Path
import pandas as pd

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    protocol=args.out/"prepared/protocol"
    labels=protocol/"training_labels";labels.mkdir(exist_ok=True)
    lock=json.loads((args.out/"splits/split_lock.json").read_text())
    # Recover labels from the union of original TRAINING-label files. No
    # scoring-only target table is read, even during materialization.
    paths=sorted((args.source/"protocol/training_labels").glob("r0_f*.csv"))
    combined=pd.concat([pd.read_csv(p) for p in paths],ignore_index=True)
    assert len(combined.drop_duplicates())==combined.row_id.nunique()
    lookup=combined.drop_duplicates("row_id").set_index("row_id")
    for f in sorted((protocol/"splits").glob("b*.json")):
        assert lock["split_sha256"][str(f.relative_to(args.out))]==hashlib.sha256(f.read_bytes()).hexdigest()
        spec=json.loads(f.read_text())
        rows=lookup.loc[spec["outer_train"]]
        assert not set(rows.index)&set(spec["outer_test"]) and rows.index.is_unique
        rows.to_csv(labels/f"{f.stem}.csv")

if __name__=="__main__":
    main()
