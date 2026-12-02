"""Check every returned synchronized product prediction against the historical ATR release."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--published',required=True,type=Path)
    parser.add_argument('--fits',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args = parser.parse_args()
    sys.path.insert(0,str(args.published))
    from codec import Ledger
    receipts = {p.parent.name:json.loads(p.read_text()) for p in args.fits.glob('*/receipt.json')}
    assert len(receipts)==20
    checks, allpairs = [], set()
    for job, frame in Ledger().iter_predictions():
        key = job['name']
        if key not in receipts:
            continue
        receipt = receipts[key]
        output = args.fits/key/'predictions.csv.gz'
        assert hashlib.sha256(output.read_bytes()).hexdigest()==receipt['output_sha256']
        fit = pd.read_csv(output)
        old = frame.loc[frame.model.eq('joint')]
        keys = ['row_id','pair_id','gene_a','gene_b','hgnc_a','hgnc_b','input_rep','target_rep','repeat','fold']
        other = fit.merge(old[keys+['prediction']],on=keys,validate='one_to_one',how='inner')
        assert len(other)==len(fit)==len(old)==3150
        diff = np.abs(other.pred_sync-other.prediction)
        assert diff.max()<1e-7,(key,diff.max())
        checks.append(dict(job=key,n=len(other),max_abs=float(diff.max()),mean_abs=float(diff.mean()),
                           sha256=receipt['output_sha256']))
        allpairs.update(other.pair_id)
    assert len(checks)==20 and len(allpairs)==15750
    body = dict(rows=sum(c['n'] for c in checks), unique_pairs=len(allpairs),jobs=len(checks),
                max_abs=max(c['max_abs'] for c in checks), original_replay_tolerance=1e-7,per_fold=checks)
    args.output.write_text(json.dumps(body,indent=2)+'\n')
    print(body['jobs'],body['rows'],body['max_abs'])


if __name__=='__main__':
    main()
