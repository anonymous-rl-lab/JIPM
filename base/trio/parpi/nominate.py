"""Fixed-budget partner selection; outcome-free evidence files only."""
from pathlib import Path
import numpy as np
import pandas as pd

IDS=['pair_id','gene_a','gene_b','hgnc_a','hgnc_b']
KEY=['batch','direction','pair_id']
RANK=['batch','direction','anchor_id']
METHODS=['unified','legacy','kpmf']
SCHEMA=['scope','batch','direction','anchor_id','anchor','n_candidates','method','partner_id','partner','pair_id','selection_score']

def pool_orient(data):
    frames=[]
    for a,b in [('a','b'),('b','a')]:
        named=data.rename(columns={'gene_'+a:'anchor','gene_'+b:'partner','hgnc_'+a:'anchor_id','hgnc_'+b:'partner_id'})
        frames.append(named)
    return pd.concat(frames,ignore_index=True)

def nominated(table, methods, scope):
    groups=table.groupby(RANK,sort=False)
    table=table.join(groups.size().rename('n_candidates'),on=RANK)
    table=table.loc[table.n_candidates.ge(10)]
    out=[]
    for method in methods:
        picks=table.sort_values(RANK+[method,'partner_id']).drop_duplicates(RANK)
        out.append(picks.rename(columns={method:'selection_score'}).assign(scope=scope,method=method)[SCHEMA])
    return pd.concat(out,ignore_index=True)

def predict(evidence, output:Path):
    early=pd.read_csv(evidence['input_table'])
    pred=pd.read_csv(evidence['treated_predictions'],usecols=lambda col:col in KEY+['treated_prediction','group'])
    if 'group' in pred:
        pred=pred.loc[pred.group.eq('primary_pair_test'),KEY+['treated_prediction']]
    singles=pd.read_csv(evidence['partner_singles'])
    if set(early.columns)!=set(['batch','direction',*IDS,'input_rep','ut_input','sr_treated_prediction','kpmf_treated_prediction']):
        raise ValueError('Input table must contain only public candidate IDs, vehicle and preexisting predictions.')
    if set(singles.columns)!=set(['batch','input_rep','partner_id','partner_single']):
        raise ValueError('Partner singles should be indexed by input culture.')
    if early.duplicated(KEY).any() or pred.duplicated(KEY).any() or singles.duplicated(['batch','input_rep','partner_id']).any():
        raise ValueError('Duplicate evidence row')
    data=early.merge(pred,on=KEY,how='outer',indicator=True,validate='one_to_one')
    if not data._merge.eq('both').all():
        raise ValueError('Candidates differ from the frozen eligible pool.')
    for m,col in zip(METHODS,['treated_prediction','sr_treated_prediction','kpmf_treated_prediction']):
        data[m]=data[col]-data.ut_input
    if not np.isfinite(data[METHODS]).all().all():
        raise ValueError('Non-finite nomination score')
    long=pool_orient(data)
    full=nominated(long,METHODS,'within_full')
    common=long.merge(singles,on=['batch','input_rep','partner_id'],how='left',validate='many_to_one')
    common=nominated(common[common.partner_single.notna()],[*METHODS,'partner_single'],'within_common')
    a,b=sorted(data.batch.unique())
    cover=data.groupby(['batch','pair_id']).size()
    if not cover.eq(2).all(): raise ValueError('Two direction-specific scores required for each pair')
    both=data.groupby('pair_id').batch.nunique().eq(2)
    candidates=data[data.pair_id.isin(both[both].index)]
    grouped=candidates.groupby(['batch',*IDS],as_index=False)[METHODS].mean()
    grouped['direction']=np.where(grouped.batch.eq(a),f'{a}_to_{b}',f'{b}_to_{a}')
    cross=nominated(pool_orient(grouped),METHODS,'cross')
    compression={'method':'gzip','mtime':0} if output.suffix=='.gz' else None
    pd.concat([full,common,cross],ignore_index=True).sort_values(['scope',*RANK,'method']).to_csv(output,index=False,compression=compression)
