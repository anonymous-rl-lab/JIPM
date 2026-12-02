"""Rebuild the original v42 confirmation ledger from both freshly fitted mechanisms."""
import json

import numpy as np
import pandas as pd


def confirmations(work, dest):
    all_rows, primary = [], []
    for branch in ['statistical','scm']:
        folder = work/('statfit' if branch=='statistical' else 'scmfit')
        report = json.loads((folder/'report.json').read_text())
        assert report['status']=='PASS'
        info = report['branches'][branch]
        assert info['all_numeric_fingerprints_exact']
        prefix = folder/'upstream/pad_direction_gain_v2'
        if branch=='statistical':
            d = pd.read_csv(prefix/'confirmation/all_relation_predictions.csv.gz',float_precision='round_trip',keep_default_na=False)
            group = 'scenario';primary_name='primary';identifier='relation_id'
            d['seed']=d.replicate_seed
            refs=['B_additive_sign','AJ_v2_sign','J_tuned_sign']
            accepted = (d[refs[0]]*d[refs[1]])==-1
        else:
            d = pd.read_csv(prefix/'scm_validation/confirmation_all_relation_predictions.csv',float_precision='round_trip')
            group='control';primary_name='none';identifier='pair_id'
            refs=['sign_B_star','sign_AJ','sign_J']
            accepted = (d[refs[0]]*d[refs[1]]==-1)&(d.score_AJ.abs()>=.05)
        assert len(d)==(81920 if branch=='statistical' else 11580)
        d['rebuilt_sign']=np.where(accepted,d[refs[1]],d[refs[0]])
        d['repaired']=(d[refs[0]]!=d.truth)&(d.rebuilt_sign==d.truth)
        d['broken']=(d[refs[0]]==d.truth)&(d.rebuilt_sign!=d.truth)
        for case,g in d.groupby(group):
            n = len(g)
            assert g[identifier].nunique()==n
            row=dict(generator=branch,condition=case,n=n,additive=int((g[refs[0]]==g.truth).sum()),
                     AJ=int((g[refs[1]]==g.truth).sum()),pure_J=int((g[refs[2]]==g.truth).sum()),
                     policy=int((g.rebuilt_sign==g.truth).sum()),repair=int(g.repaired.sum()),
                     harm=int(g.broken.sum()))
            row['net_gain_pp']=100*(row['repair']-row['harm'])/n
            all_rows.append(row)
            if case==primary_name:
                z=g[[identifier,'seed','truth',*refs,'rebuilt_sign','repaired','broken']].copy()
                z.columns=['instance_id','seed','truth','additive','AJ','pure_J','policy','repaired','broken']
                z.insert(0,'generator',branch); primary.append(z)
        (dest/f'{branch}_refit_fingerprints.json').write_text(json.dumps(report,indent=2)+'\n')
    counts=pd.DataFrame(all_rows)
    assert counts.groupby('generator').size().to_dict()=={'scm':3,'statistical':8}
    first=counts.query('generator=="statistical" and condition=="primary"').iloc[0]
    second=counts.query('generator=="scm" and condition=="none"').iloc[0]
    assert (first.n,first.repair,first.harm)==(10240,813,0)
    assert (second.n,second.repair,second.harm)==(3860,1803,46)
    return counts,pd.concat(primary,ignore_index=True)

