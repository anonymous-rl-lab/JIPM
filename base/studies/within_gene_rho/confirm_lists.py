"""Test each frozen cross-batch choice separately in each target replicate."""
from pathlib import Path
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
data = pd.read_csv(root/'pairs.csv.gz')
choices = pd.read_csv(root/'output/crossbatch_anchors.csv')
common = set(data.loc[data.batch.eq(2023),'pair_id']) & set(data.loc[data.batch.eq(2022),'pair_id'])
records = []
for (year,rep), pairs in data[data.pair_id.isin(common)].groupby(['batch','target_rep']):
    for a,b in [('a','b'),('b','a')]:
        cols = {'gene_'+a:'anchor','gene_'+b:'partner','hgnc_'+b:'partner_id'}
        oriented = pairs.rename(columns=cols)[['anchor','partner','partner_id','observed_rho']]
        if a=='a':
            first=oriented
        else:
            oriented=pd.concat([first,oriented],ignore_index=True)
    ranked=oriented.sort_values(['observed_rho','partner_id']).copy()
    grouped=ranked.groupby('anchor')
    ranked['rank'] = grouped.cumcount()+1
    ranked['qualifies'] = ranked['rank'].le((grouped.partner.transform('size')+9)//10) & ranked.observed_rho.lt(0)
    ranked=ranked.set_index(['anchor','partner'],verify_integrity=True)
    for item in choices[choices.target_batch.eq(year)].itertuples():
        record=dict(source_batch=item.source_batch,target_batch=year,anchor=item.anchor,target_rep=rep)
        for model in ('sr','kpmf'):
            partner=getattr(item,model+'_partner')
            row=ranked.loc[(item.anchor,partner)]
            record.update({model+'_partner':partner,model+'_rank':int(row['rank']),model+'_rho':row.observed_rho,model+'_hit':row.qualifies})
        records.append(record)
out=pd.DataFrame(records)
out.to_csv(root/'output/crossbatch_separate_replicates.csv',index=False)
both=out.groupby(['source_batch','target_batch','anchor'])[['sr_hit','kpmf_hit']].all().reset_index()
print(both.groupby('target_batch')[['sr_hit','kpmf_hit']].sum())
changes=pd.read_csv(root/'output/crossbatch_changes.csv')
print(changes.merge(both,on=['source_batch','target_batch','anchor'])[['source_batch','anchor','sr_partner','kpmf_partner','sr_hit_y','kpmf_hit_y']].to_string(index=False))
detail=choices[['source_batch','target_batch','anchor','sr_partner','kpmf_partner']].merge(both,on=['source_batch','target_batch','anchor'],validate='one_to_one')
detail['change']=np.select([detail.sr_hit & ~detail.kpmf_hit,~detail.sr_hit & detail.kpmf_hit],['repair','loss'],default='tied')
detail.to_csv(root/'output/crossbatch_both_replicates_required.csv',index=False)
