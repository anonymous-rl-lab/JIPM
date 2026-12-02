"""Score fixed early decisions and compare native 29-slot decoders pair by pair."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

KEY=['a','b']
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    opt=p.parse_args();w=opt.work;out=opt.out
    f=out/'early_gate_sealed92.csv'
    lock=json.loads((out/'early_gate_lock.json').read_text())
    assert hashlib.sha256(f.read_bytes()).hexdigest()==lock['prediction_sha256']
    new=pd.read_csv(f,float_precision='round_trip')
    truth=pd.read_csv(w/'hsp56/hsp56/results/all_92_pairs.csv')
    d=new.merge(truth[KEY+['name_a','name_b','truth_rate','truth_duration','true_switch','P_D_T_joint_correct']],on=KEY,validate='one_to_one')
    for col in ['base','adjusted']:
        for t in ['rate','duration']:
            sign=d[col+'_'+t]
            d[col+'_'+t+'_parent']=np.select([sign.gt(0),sign.lt(0)],[d.name_a,d.name_b],default='TIE')
        d[col+'_both']=(d[col+'_rate_parent']==d.truth_rate)&(d[col+'_duration_parent']==d.truth_duration)
    assert (d.P_D_T_joint_correct==d.base_both).all()
    d['change']=d.adjusted_both.astype(int)-d.base_both.astype(int)
    d.to_csv(out/'early_gate_all_pairs.csv',index=False)
    records=[]
    for panel,cohort in d.groupby('panel'):
        for stratum,g in [('all',cohort),('switch',cohort[cohort.true_switch]),('stable',cohort[~cohort.true_switch])]:
            records.append(dict(panel=panel,stratum=stratum,n=len(g),opportunities=g.B2_switch_opportunity.sum(),accepted=g.accepted.sum(),base_both=g.base_both.sum(),adjusted_both=g.adjusted_both.sum(),gains=(g.change>0).sum(),losses=(g.change<0).sum(),retained=(g.base_both&g.adjusted_both).sum()))
    early=pd.DataFrame(records)
    early.to_csv(out/'early_gate_summary.csv',index=False);print(early.to_string(index=False))
    dec=pd.read_csv(w/'decoder/decoder_refit/results/decisions.csv').query("model=='J'")
    rows=[]
    for model,base in [('absolute_margin','nested_logistic'),('absolute_margin','legacy_ratio'),('nested_logistic','legacy_ratio')]:
        c=dec[dec.decoder==model].copy()
        b=dec[dec.decoder==base].copy()
        under_test=['called_switch','correct','rate_endpoint','duration_endpoint','rank']
        q=c[KEY+['a_symbol','b_symbol','rate_y','duration_y','true_switch']+under_test].merge(b[KEY+under_test],on=KEY,suffixes=('_new','_old'),validate='one_to_one')
        assert len(q)==144 and q.called_switch_new.sum()==q.called_switch_old.sum()==29
        q['candidate']=model;q['reference']=base
        q['truth_rate']=np.where(q.rate_y>0,q.a_symbol,q.b_symbol)
        q['truth_duration']=np.where(q.duration_y>0,q.a_symbol,q.b_symbol)
        q['change']=q.correct_new.astype(int)-q.correct_old.astype(int)
        rows.append(q)
    rows=pd.concat(rows,ignore_index=True)
    rows[rows.change!=0].to_csv(out/'decoder29_fixes_losses.csv',index=False)
    compact=[]
    for (cand,ref),cohort in rows.groupby(['candidate','reference']):
        for stratum,g in [('all',cohort),('switch',cohort[cohort.true_switch]),('stable',cohort[~cohort.true_switch])]:
            compact.append(dict(candidate=cand,baseline=ref,stratum=stratum,n=len(g),baseline_both=g.correct_old.sum(),candidate_both=g.correct_new.sum(),gains=(g.change>0).sum(),losses=(g.change<0).sum(),retained=(g.correct_new&g.correct_old).sum()))
    report=pd.DataFrame(compact)
    report.to_csv(out/'decoder29_summary.csv',index=False)
    print(report.to_string(index=False))
    changed=rows.query("candidate=='absolute_margin' and reference=='nested_logistic' and change!=0")
    print(changed[['a_symbol','b_symbol','truth_rate','truth_duration','true_switch','change','rate_endpoint_old','duration_endpoint_old','rate_endpoint_new','duration_endpoint_new']].to_string(index=False))
if __name__=='__main__': main()
