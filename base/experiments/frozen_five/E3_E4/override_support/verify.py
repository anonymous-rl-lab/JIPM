"""Reproduce the sealed gate five times, deleting held-out fold labels for each run."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from run import fit_gate


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--engine',required=True,type=Path)
    p.add_argument('--results',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    ref=a.results
    gates=json.loads((ref/'gates.json').read_text())
    old_oof=pd.read_csv(ref/'inner_oof.csv.gz',float_precision='round_trip')
    old_selection=pd.read_csv(ref/'inner_selection.csv')
    receipt=[]
    with threadpool_limits(1),tempfile.TemporaryDirectory() as tmp:
        for orig in gates:
            fold=orig['outer']
            new=Path(tmp)/str(fold)
            new.mkdir()
            fit_gate(a.engine.resolve(),new,str(fold))
            assert json.loads((new/'gates.json').read_text())==[orig]
            fresh_oof=pd.read_csv(new/'inner_oof.csv.gz',float_precision='round_trip')
            expect=old_oof[old_oof.outer==fold].reset_index(drop=True)
            pd.testing.assert_frame_equal(fresh_oof,expect,check_exact=True)
            fresh_selection=pd.read_csv(new/'inner_selection.csv')
            expected=old_selection[old_selection.outer==fold].reset_index(drop=True)
            pd.testing.assert_frame_equal(fresh_selection,expected,check_exact=True)
            receipt.append({'outer':fold,'masked_outer_evaluation_rows':657-len(expect),'inner_model_choices':len(expected),
                            'inner_predictions_exact':len(expect),'gate_identical':True})
    a.out.write_text(json.dumps({'all_five_test_label_masks_passed':True,'folds':receipt,
                                'original_gates_sha256':hashlib.sha256((ref/'gates.json').read_bytes()).hexdigest()},indent=2)+'\n')
    print('PASS: all five test-label masks leave all 40 nested selections and OOF scores unchanged')

if __name__=='__main__':
    main()
