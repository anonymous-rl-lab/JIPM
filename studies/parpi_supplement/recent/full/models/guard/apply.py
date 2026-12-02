"""Apply the user's no-switch-on-agreement rule without reading outcome data."""
import argparse
from pathlib import Path
import pandas as pd

SLOT = ['scope','source_year','target_year','input_rep','anchor_id']
IDS = ['partner_id','partner','pair_id']

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--noms',type=Path,nargs='+',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    cols = SLOT+IDS+['eq_rank_sum','full_rank','base_worst_rank','base_sum_rank','shortlisted']
    data=pd.concat([pd.read_csv(args.inputs/f'candidates_{year}.csv.gz',usecols=cols)
                    for year in (2022,2023)],ignore_index=True)
    def top(frame,ranks):
        return frame.sort_values(SLOT+ranks+['partner_id']).drop_duplicates(SLOT)
    eq=top(data,['eq_rank_sum','full_rank'])
    base=top(data[data.shortlisted],['base_worst_rank','base_sum_rank','full_rank'])
    guard=eq[SLOT+IDS].merge(base[SLOT+['partner_id']],on=SLOT,validate='one_to_one',suffixes=('_equal','_base'))
    guard['agreement']=guard.partner_id_equal.eq(guard.partner_id_base)
    membership=data.loc[data.shortlisted,SLOT+IDS]
    choices=[]
    for path in args.noms:
        df=pd.read_csv(path,usecols=SLOT+['method','partner_id'])
        p=df.merge(guard[SLOT+['partner_id_equal','agreement']],on=SLOT,validate='one_to_one',how='outer',indicator=True)
        assert len(p)==1756 and p['_merge'].eq('both').all() and p.method.nunique()==1
        p.loc[p.agreement,'partner_id']=p.loc[p.agreement,'partner_id_equal']
        p=p[SLOT+['partner_id','method','agreement']].merge(membership,on=SLOT+['partner_id'],validate='one_to_one')
        assert len(p)==1756
        p['method']=p.method+'_disagree'
        choices.append(p)
    out=pd.concat(choices).sort_values(['method']+SLOT)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    out.to_csv(args.out,index=False)

if __name__=='__main__':
    main()
