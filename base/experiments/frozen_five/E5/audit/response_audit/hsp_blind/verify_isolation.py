"""Invalidate both endpoints' labels and verify frozen outer and selected inner fits."""
from pathlib import Path
import json
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE/'archive/scale'))
from run import HistoricalDesign

import numpy as np
import pandas as pd


def main():
    design = HistoricalDesign(HERE/'input')
    stored = pd.read_csv(HERE/'results/rebuilt/calibration.csv.gz')
    stored = stored[stored.model=='A'].set_index(['a','b','inner_a','inner_b'])
    outer = pd.read_csv(HERE/'results/rebuilt/pairs.csv').query("model=='A'").set_index(['a','b'])
    nrows=0
    four_gene_sets=set()
    error = {'outer':0., 'inner':0.}
    archived_y=design.y.astype(float)
    for i, (a,b) in enumerate(design.pairs):
        ga,gb=design.genes[a],design.genes[b]
        inner_available=[j for j,p in enumerate(design.pairs) if {a,b}.isdisjoint(p)]
        # Every archived inner prediction row must be exactly the expected eligible training pair.
        sub=stored.loc[(ga,gb)]
        assert len(sub)==len(inner_available)
        for j in inner_available:
            p,q=design.pairs[j]
            row=sub.loc[(design.genes[p],design.genes[q])]
            assert row.true_rate==archived_y[design.dual[j,0]]
            assert row.true_duration==archived_y[design.dual[j,1]]
            four_gene_sets.add(tuple(sorted([a,b,p,q])))
        nrows+=len(sub)
        j=inner_available[i%len(inner_available)]
        p,q=design.pairs[j]
        baseline=outer.loc[(ga,gb),['rate_base','duration_base']].to_numpy(float)
        inner=sub.loc[(design.genes[p],design.genes[q]),['rate_score','duration_score']].to_numpy(float)
        for name,exclude,idx,expected in [('outer',[a,b],i,baseline),('inner',[a,b,p,q],j,inner)]:
            design.y=archived_y.copy()
            blocked=np.isin(design.a,exclude)|np.isin(design.b,exclude)
            design.y[blocked]=np.nan
            assert np.isnan(design.y[design.dual[idx]]).all()
            score,_=design.train_predict(exclude,design.dual[idx])
            error[name]=max(error[name],float(abs(score[0,0]-expected).max()))
            assert np.isfinite(score[0,0]).all()
    assert max(error.values())<1.e-14
    report=dict(outer_targets_masked_then_refit=144,inner_targets_masked_then_refit=144,
                unique_four_gene_exclusion_sets_verified=len(four_gene_sets),
                inner_rows_audited=nrows, max_abs_difference_from_unmasked_archived_scores=error)
    (HERE/'results/isolation_check.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)


if __name__=='__main__':
    main()
