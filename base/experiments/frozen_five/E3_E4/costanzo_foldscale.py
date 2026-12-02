"""Matched Costanzo sensitivity holding the native v43 solver, input descriptors and search fixed.
Only phenotype nonlinear RMS moves from the entire panel to each fit's training rows.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('engine','measurement-adapter','native','out'):
        parser.add_argument('--'+name, type=Path, required=True)
    a=parser.parse_args()
    base,adapter,old,out = (p.resolve() for p in (a.engine,a.measurement_adapter,a.native,a.out))
    out.mkdir(parents=True,exist_ok=False)
    os.environ['PAD_OUTPUT_ROOT']=str(out)
    import numpy as np
    import pandas as pd
    from threadpoolctl import threadpool_limits
    sys.path[:0]=[str(adapter),str(base/'src/pad')]
    import kernel as k
    import nested
    from costanzo_d_adapter import encode_costanzo_d
    table=pd.read_csv(base/'data/prepared/Costanzo.csv')
    archive=json.loads((base/'data/costanzo/costanzo_matched_records.json').read_text())
    raw=encode_costanzo_d(archive, list(zip(table.a,table.b)))
    with np.load(base/'data/prepared/Costanzo.npz') as saved:
        for key in ('odd','xd','xdr'):
            np.testing.assert_array_equal(saved[key],raw[key])
    odd,even=raw['odd'],raw['symmetric']
    scales={}
    phenotype={}
    def kernel_for_rows(tr):
        rows=tuple(tr)
        if rows not in phenotype:
            odd_scale = k.rms(odd[tr]); even_scale=k.rms(even[tr])
            u,v=np.tanh(odd/odd_scale),np.tanh(even/even_scale)
            direct=np.c_[u,v]
            phenotype[rows]=(k.rbf(direct,direct),k.rbf(np.c_[-u,v],direct))
            scales[str(len(scales))]={'n_rows':len(rows),'rows':list(map(int,rows)),
                                      'odd_scale':odd_scale.tolist(),'symmetric_scale':even_scale.tolist()}
        return phenotype[rows]
    native_data = k.Data
    class FoldScaled(native_data):
        def __init__(self,name):
            super().__init__(name)
            self.expr=(k.rbf(self.z['xp'],self.z['xp']),k.rbf(self.z['xpr'],self.z['xp']))
        def components(self,tr):
            c,r=super().components(tr)
            d,dr=kernel_for_rows(tr)
            if self.kind=='PaD':
                c[2]=self.expr[0]*d
                r[2]=self.expr[1]*dr
            else:
                c[2]=(self.expr[0]+d)/2
                r[2]=(self.expr[1]+dr)/2
            return c,r
        kind='PaD'
    class FoldScaledAdd(FoldScaled):
        kind='A_match'
        def __init__(self,name,family):
            assert family==self.kind
            super().__init__(name)
            self.weights=k.WEIGHTS
    k.Data=FoldScaled
    nested.Control=FoldScaledAdd
    with threadpool_limits(limits=1):
        for family in ('PaD','A_match'):
            nested.train('Costanzo',family)
    (out/'fitted_scales.json').write_text(json.dumps(scales,indent=2)+'\n')
    uniqueouter=[set(table.index[table.fold!=fold]) for fold in sorted(set(table.fold))]
    for record in scales.values():
        train=set(record['rows'])
        assert any(train==t1 or any(train==t1.intersection(t2) for t2 in uniqueouter) for t1 in uniqueouter)
    evidence=table[['a','b','pair','fold','target','single_fitness_missing']].copy()
    evidence['truth_sign']=table.target
    assert set(evidence.truth_sign)=={-1,1}
    for family in ('PaD','A_match'):
        for arm,where in [('v43',old),('fold',out/'costanzo')]:
            pred=pd.read_csv(where/(family+'_predictions.csv'))
            assert pred[['a','b']].equals(table[['a','b']])
            np.testing.assert_array_equal(2*pred.target.to_numpy()-1,table.target.to_numpy())
            col=family+'_'+arm
            evidence[col]=pred.direction
            evidence[col+'_correct']=(pred.direction*evidence.truth_sign)>0
    report={'n_raw_layouts':len(archive),'n_pairs':len(table),'n_with_missing_single':int(table.single_fitness_missing.sum()),
            'n_distinct_inner_or_outer_training_sets':len(scales),'original_odd_xd_xdr_bitwise_match':True,
            'adapter_hash':hashlib.sha256((adapter/'costanzo_d_adapter.py').read_bytes()).hexdigest(),'counts':{},'paired_changes':{}}
    for arm in ('v43','fold'):
        for family in ('PaD','A_match'):
            c=family+'_'+arm+'_correct'
            report['counts'][c]=int(evidence[c].sum())
    for old_col,new_col in [('PaD_v43','PaD_fold'),('A_match_v43','A_match_fold'),('A_match_fold','PaD_fold'),('A_match_v43','PaD_v43')]:
        old_ok=evidence[old_col+'_correct']
        new_ok=evidence[new_col+'_correct']
        k0=old_col+'_to_'+new_col
        evidence[k0]=np.select([~old_ok&new_ok,old_ok&~new_ok],['repaired','lost'],default='unchanged')
        report['paired_changes'][k0]={state:evidence.loc[evidence[k0]==state,'pair'].tolist() for state in ('repaired','lost')}
        report['paired_changes'][k0]['net']=int(new_ok.sum()-old_ok.sum())
    evidence.to_csv(out/'pairs.csv',index=False)
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
if __name__=='__main__':
    main()
