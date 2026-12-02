"""Calculate the reachable paired gains given the deployed restriction, only after scoring."""
from pathlib import Path
import argparse
import pandas as pd

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scores',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    allrows=pd.read_csv(args.scores)
    d=allrows.loc[allrows.scope.eq('cross')].copy()
    d['allowed']=d.selected_equal | d.equal_partner_id.ne(d.base_partner_id)
    guarded=[x for x in d if x.startswith('selected__') and x.endswith('_disagree')]
    d['proposed']=d.selected_equal | d[guarded].any(axis=1)
    assert (d.proposed<=d.allowed).all()
    allowed_cases=d[d.allowed&d.hit].groupby(['source_year','anchor_id']).partner.agg(lambda s:'|'.join(sorted(s)))
    group=['source_year','target_year','anchor_id','anchor']
    rows=d[group].drop_duplicates()
    rows=rows.merge(d[d.selected_equal][group+['partner','hit','rho1','rho2']].rename(columns={'partner':'equal_partner','hit':'equal_hit','rho1':'equal_rho1','rho2':'equal_rho2'}),on=group,validate='one_to_one')
    for field,mask in [('guarded_proposals',d.proposed),('eligible_shortlist',d.allowed),('full_shortlist',d.allowed|~d.allowed)]:
        h=d[(d.hit)&mask].groupby(group).size().rename(field+'_n_hits').reset_index()
        rows=rows.merge(h,on=group,how='left',validate='one_to_one')
        rows[field+'_n_hits']=rows[field+'_n_hits'].fillna(0).astype(int)
    rows=rows.merge(allowed_cases.rename('eligible_hit_partners').reset_index(),on=['source_year','anchor_id'],how='left',validate='one_to_one')
    args.out.mkdir(parents=True,exist_ok=True)
    rows.to_csv(args.out/'constraint_anchor_ceiling.csv',index=False)
    output=[]
    for (source,target),v in rows.groupby(['source_year','target_year']):
        base=int(v.equal_hit.sum())
        for label in ['guarded_proposals','eligible_shortlist','full_shortlist']:
            anyhit=v[label+'_n_hits'].gt(0)
            max_gain=int((~v.equal_hit&anyhit).sum())
            ceiling=int(anyhit.sum())
            assert ceiling==base+max_gain
            output.append(dict(source_year=source,target_year=target,search_space=label,n=len(v),original_equal=base,perfect_selection_hits=ceiling,largest_possible_gain=max_gain,min_one_sided_exact_sign_p_if_zero_losses=2.**(-max_gain)))
    pd.DataFrame(output).to_csv(args.out/'constraint_ceiling_summary.csv',index=False)

if __name__=='__main__':
    main()
