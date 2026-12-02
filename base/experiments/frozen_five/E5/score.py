"""Score sealed predictions and freshly refitted native arms using both endpoints per relation."""
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd
import numpy as np

KEY=['a','b']
def summary(rows):
    output=[]
    for (panel,ref),group in rows.groupby(['panel','reference']):
        for name,d in [('all',group),('switch',group[group.true_switch]),('stable',group[~group.true_switch])]:
            base,dst=d.reference_both,d.frozen_both
            output.append(dict(panel=panel,reference=ref,stratum=name,n=len(d),reference_both=int(base.sum()),frozen_both=int(dst.sum()),fixes=int((~base&dst).sum()),harms=int((base&~dst).sum()),retained=int((base&dst).sum()),neither=int((~base&~dst).sum())))
    return pd.DataFrame(output)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--work',required=True,type=Path)
    ap.add_argument('--transfer',required=True,type=Path)
    ap.add_argument('--out',required=True,type=Path)
    args=ap.parse_args(); out=args.out
    out.mkdir(exist_ok=True,parents=True)
    src=args.transfer/'sealed92.csv'
    lock=json.loads((args.transfer/'prediction_lock.json').read_text())
    assert hashlib.sha256(src.read_bytes()).hexdigest()==lock['forecast_sha256']
    new=pd.read_csv(src)
    combined=[]
    for panel in ('hsp36','hsp56'):
        if panel=='hsp36':
            d=pd.read_csv(args.work/'hsp36/hsp36/results/all_36_relations.csv').rename(columns={'truth_switch':'true_switch'})
            refs=['P_D_T','B1_nearest']; pred_type=''
            q=new.query("partition=='revisit'")
        else:
            d=pd.read_csv(args.work/'hsp56/hsp56/results/all_92_pairs.csv').query("partition=='bridge'")
            refs=['P_D_T','K_repair','R_taskrank','B2_readout'];pred_type='predicted_'
            q=new.query("partition=='bridge'")
        d=d.merge(q,on=KEY,validate='one_to_one')
        assert len(d)==len(q)
        for endpoint in ['rate','duration']:
            x=d[endpoint+'_score']
            d['frozen_'+endpoint]=np.select([x.gt(1e-10),x.lt(-1e-10)],[d.name_a,d.name_b],default='TIE')
        d['frozen_both']=(d.frozen_rate==d.truth_rate)&(d.frozen_duration==d.truth_duration)
        for ref in refs:
            temp=d.assign(panel=panel,reference=ref,reference_rate=d[f'{ref}_{pred_type}rate'],reference_duration=d[f'{ref}_{pred_type}duration'])
            temp['reference_both']=(temp.reference_rate==temp.truth_rate)&(temp.reference_duration==temp.truth_duration)
            temp['change']=temp.frozen_both.astype(int)-temp.reference_both.astype(int)
            combined.append(temp[['panel','reference','a','b','name_a','name_b','truth_rate','truth_duration','true_switch','reference_rate','reference_duration','reference_both','rate_score','duration_score','frozen_rate','frozen_duration','frozen_both','change']])
    records=pd.concat(combined,ignore_index=True)
    records.to_csv(out/'paired92_by_comparator.csv',index=False)
    records[records.change!=0].to_csv(out/'fixes_losses.csv',index=False)
    report=summary(records)
    report.to_csv(out/'paired_summary.csv',index=False)
    print(report.to_string(index=False))

if __name__=='__main__':
    main()
