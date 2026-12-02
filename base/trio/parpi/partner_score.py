"""Reproduce the archived partner decision tables; evaluate frozen upstream predictions."""
from pathlib import Path
import argparse
import hashlib
import json
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
from nominate import IDS, RANK, pool_orient, predict as nominate_partners
RESULT=HERE/'results'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def columns_input(original,tmp):
    p=original/'pairs.csv.gz'
    early=pd.read_csv(p,usecols=['batch','direction',*IDS,'input_rep','ut_input','sr_treated_prediction','kpmf_treated_prediction'])
    # 17 significant decimal digits preserve the round trip through pandas CSV.
    f=tmp/'input.csv';early.to_csv(f,index=False,float_format='%.17g')
    singles=[]
    for b in sorted(early.batch.unique()):
        s=pd.read_csv(original/'stage'/f'anchor_singles_{b}.csv')
        for j in (1,2):
            ss=s[['hgnc_id',f'anchor_rho{j}']].copy()
            ss.columns=['partner_id','partner_single']
            singles.append(ss.assign(batch=b,input_rep=j))
    ss=pd.concat(singles);f2=tmp/'partner_singles.csv';ss.to_csv(f2,index=False)
    return f,f2,ss

def truth_groups(original,singles):
    t=pd.read_csv(original/'pairs.csv.gz',usecols=['batch','direction','input_rep','target_rep',*IDS,'observed_rho'])
    long=pool_orient(t)
    common=long.merge(singles,on=['batch','input_rep','partner_id'],how='left',validate='many_to_one')
    c=common[common.partner_single.notna()]
    shared=t.groupby('pair_id').batch.nunique().eq(2)
    cross=long[long.pair_id.isin(shared[shared].index)].copy()
    ans=[]
    def ranked(g,scope,readout):
        y=g.sort_values(RANK+['observed_rho','partner_id']).copy()
        grp=y.groupby(RANK)
        y['actual_rank']=grp.cumcount()+1
        y['size']=grp.partner_id.transform('size')
        y['hit']=(y.observed_rho<0)&(y.actual_rank<=(y['size']+9)//10)
        y['best']=(y.actual_rank==1)&(y.observed_rho<0)
        ans.append(y.assign(scope=scope,readout=readout)[['scope',*RANK,'partner_id','actual_rank','observed_rho','size','hit','best','readout']])
    ranked(long,'within_full','opposite_replicate')
    ranked(c,'within_common','opposite_replicate')
    sorts=sorted(t.batch.unique())
    cross['evaluation_batch']=cross.batch
    cross['batch']=cross.evaluation_batch.map(dict(zip(sorts,sorts[::-1])))
    cross['direction']=cross.batch.astype(str)+'_to_'+cross.evaluation_batch.astype(str)
    mean=cross.groupby(RANK+['partner_id'],as_index=False).observed_rho.mean()
    ranked(mean,'cross','mean')
    for rep,g in cross.groupby('target_rep'):ranked(g,'cross',f'rep{rep}')
    return pd.concat(ans,ignore_index=True)

def compare(df):
    keys=['scope','batch','direction','anchor','anchor_id','readout']
    cand=df[df.method.eq('unified')].drop(columns='method')
    out=[]
    for m in ['legacy','kpmf','partner_single']:
        ref=df[df.method.eq(m)].drop(columns='method')
        if ref.empty:continue
        j=cand.merge(ref,on=keys,how='inner',validate='one_to_one',suffixes=('_unified','_reference'))
        j['reference']=m
        j['partner_changed']=j.partner_id_unified!=j.partner_id_reference
        j['hit_change']=j.hit_unified.astype(int)-j.hit_reference.astype(int)
        j['best_change']=j.best_unified.astype(int)-j.best_reference.astype(int)
        out.append(j)
    return pd.concat(out,ignore_index=True)

def compare_archive(rows,original):
    t=rows[rows.readout.isin(['opposite_replicate','both','mean'])]
    archive={
        ('within_full','opposite_replicate'):('anchor_ledger.csv',['batch','direction','anchor']),
        ('within_common','opposite_replicate'):('single_partner_baseline_ledger.csv',['batch','direction','anchor']),
        ('cross','mean'):('crossbatch_anchors.csv',['source_batch','anchor']),
        ('cross','both'):('crossbatch_both_replicates_required.csv',['source_batch','anchor'])}
    total=0
    for (sc,read),(file,idx) in archive.items():
        expect=pd.read_csv(original/'output'/file)
        for old, tag in [('legacy','sr'),('kpmf','kpmf'),('partner_single','partner_single')]:
            if f'{tag}_hit' not in expect:continue
            items=t[t.scope.eq(sc)&t.readout.eq(read)&t.method.eq(old)].copy()
            if sc=='cross':items['source_batch']=items['batch']
            checked=items.merge(expect,on=idx,validate='one_to_one')
            assert len(checked)==len(expect)==len(items)
            assert checked[f'{tag}_partner'].eq(checked.partner).all()
            assert checked[f'{tag}_hit'].eq(checked.hit).all()
            total+=len(checked)
    return total

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',type=Path,default=HERE/'staging/within_gene_rho_v1')
    ap.add_argument('--predictions',type=Path,required=True)
    ap.add_argument('--result',type=Path,default=RESULT)
    a=ap.parse_args();dest=a.result;dest.mkdir(parents=True,exist_ok=True);tmp=dest/'inputs';tmp.mkdir(exist_ok=True)
    f,s,ss=columns_input(a.source,tmp)
    name=dest/'sealed_nominations.csv.gz'
    nominate_partners({'input_table':f,'partner_singles':s,'treated_predictions':a.predictions},name)
    seal={'predictions_sha256':sha(a.predictions),'nomination_sha256':sha(name),'exposed_inputs':['candidate identifiers','source untreated double','sealed treated predictions','source singles on common pool']}
    (dest/'seal.json').write_text(json.dumps(seal,indent=2)+'\n')
    # Target outcomes enter only after the nomination file is committed.
    assert sha(name)==seal['nomination_sha256']
    nominate=pd.read_csv(name)
    truth=truth_groups(a.source,ss)
    key=['scope',*RANK,'partner_id']
    assert not truth.duplicated(key+['readout']).any()
    within=nominate[~nominate.scope.eq('cross')].merge(truth[~truth.scope.eq('cross')],on=key,validate='many_to_one')
    cross=nominate[nominate.scope.eq('cross')].merge(truth[truth.scope.eq('cross')],on=key,validate='many_to_many')
    scored=pd.concat([within,cross],ignore_index=True)
    counts=scored.groupby(['scope',*RANK,'method']).size()
    assert (counts.loc['cross']==3).all() and (counts.drop('cross')==1).all()
    assert (scored.n_candidates==scored['size']).all()
    base=cross[cross.readout.eq('mean')].copy().sort_values([*RANK,'method'])
    r=cross[cross.readout.isin(['rep1','rep2'])].groupby([*RANK,'method'])
    both=r[['hit','best']].all().sort_index()
    assert both.index.equals(pd.MultiIndex.from_frame(base[[*RANK,'method']]))
    base[['hit','best']]=both.to_numpy();base['readout']='both';base[['actual_rank','observed_rho']]=np.nan
    scored=pd.concat([scored,base],ignore_index=True)
    archive_match=compare_archive(scored,a.source)
    scored.to_csv(dest/'scored_ledger.csv.gz',index=False)
    out=compare(scored);out.to_csv(dest/'comparison_ledger.csv.gz',index=False)
    out[out.hit_change.ne(0)].to_csv(dest/'new_and_lost_hits.csv',index=False)
    out[out.partner_changed].to_csv(dest/'changed_nominations.csv',index=False)
    group=['scope','batch','direction','readout','reference']
    summary=out.groupby(group,as_index=False).agg(anchors=('anchor','size'),unified_hits=('hit_unified','sum'),reference_hits=('hit_reference','sum'),changed=('partner_changed','sum'),repairs=('hit_change',lambda x:(x==1).sum()),losses=('hit_change',lambda x:(x==-1).sum()),unified_best=('best_unified','sum'),reference_best=('best_reference','sum'))
    summary.to_csv(dest/'task_counts.csv',index=False)
    ss=summary[summary.readout.eq('opposite_replicate')].copy()
    for col in ['unified_hits','reference_hits','unified_best','reference_best']:ss[col+'_rate']=ss[col]/ss.anchors
    rates=ss.groupby(['scope','reference'])[[k+'_rate' for k in ['unified_hits','reference_hits','unified_best','reference_best']]].mean()
    totals=ss.groupby(['scope','reference'])[['anchors','changed','repairs','losses']].sum()
    by=rates.join(totals).reset_index();by.to_csv(dest/'primary_rates.csv',index=False)
    # Use the registered v42 conditional anchor reweighting, with the same seed.
    sys.path.insert(0,str(a.source.resolve()))
    from anchor_bootstrap import boot
    sensitivity={}
    for (scope,ref),rows in out[out.readout.eq('opposite_replicate')].groupby(['scope','reference']):
        result=boot(rows,('hit_unified','hit_reference'))
        sensitivity[scope+'/'+ref]=result
    (dest/'anchor_reweighting.json').write_text(json.dumps(sensitivity,indent=2)+'\n')
    receipt={'old_scored_rows_rechecked':archive_match,'focal_predictions':len(pd.read_csv(f)),'decision_hash':seal['nomination_sha256'],'summary':by.to_dict('records')}
    (dest/'reproduction.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))

if __name__=='__main__':main()
