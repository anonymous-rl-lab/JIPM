"""Fit one previously specified Hsp12 rule on the original v42 common training partition."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.linalg import solve

KEY=['a','b']
TASKS=['rate','duration']

def load_module(tag, filename):
    module=importlib.util.module_from_spec(spec:=importlib.util.spec_from_file_location(tag,filename))
    spec.loader.exec_module(module)
    return module

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def expression_scores(path,rows):
    with np.load(path,allow_pickle=False) as a:
        source=pd.MultiIndex.from_arrays([a['u'],a['v']])
        ix=source.get_indexer(pd.MultiIndex.from_frame(rows[KEY]))
        assert source.is_unique and (ix>=0).all()
        return a['xp'][ix],a['xpr'][ix]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for n in ['engine','hsp-audit','out']:
        parser.add_argument('--'+n,required=True,type=Path)
    opt=parser.parse_args()
    out=opt.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    archived=opt.hsp_audit/'response_audit/hsp_blind/archive/scale'
    sys.path.insert(0,str(archived/'archive'))
    trainer=load_module('matched_frozen',archived/'archive/fit.py')
    amp=load_module('frozen_paircount',archived/'paired_objectives.py')
    p=opt.engine/'studies/gb37'
    source=p/'hsp12_56/inputs'
    ref36=p/'hsp12_36/inputs'
    train=pd.read_csv(source/'train.csv')
    pd.testing.assert_frame_equal(train,pd.read_csv(ref36/'train.csv'))
    members=pd.read_csv(source/'pairs.csv')
    q=members[members.partition.isin(['bridge','revisit'])].copy()
    pd.testing.assert_frame_equal(q[q.partition.eq('revisit')][KEY].sort_values(KEY).reset_index(drop=True),
                                pd.read_csv(ref36/'test_pairs.csv').sort_values(KEY).reset_index(drop=True))
    trp=set(map(tuple,train[KEY].values))
    trgenes=set(train.a)|set(train.b)
    assert len(train)==280 and len(trp)==228 and len(trgenes)==39
    assert len(q)==92 and set(map(tuple,q[KEY].values)).isdisjoint(trp)
    is_seen=q.a.isin(trgenes).astype(int)+q.b.isin(trgenes).astype(int)
    assert (is_seen[q.partition=='bridge']==1).all() and (is_seen[q.partition=='revisit']==0).all()
    ph=pd.read_csv(source/'phenotypes.csv',usecols=KEY+['s_a_kcl','s_b_kcl','d_kcl']).rename(columns={'s_a_kcl':'s_a','s_b_kcl':'s_b','d_kcl':'d'})
    oldph=pd.read_csv(ref36/'phenotype.csv')[KEY+['s_a','s_b','d']]
    merged=ph.merge(oldph,on=KEY,validate='one_to_one',suffixes=('_new','_old'))
    assert len(merged)==len(ph)
    for col in ['s_a','s_b','d']: np.testing.assert_array_equal(merged[col+'_old'],merged[col+'_new'])
    qt=q[KEY].merge(pd.DataFrame({'task':TASKS}),how='cross')
    rows=pd.concat([train,qt],ignore_index=True).merge(ph,on=KEY,how='left',sort=False,validate='many_to_one')
    assert rows.y.iloc[len(train):].isna().all() and rows[['s_a','s_b','d']].gt(0).all().all()
    expr,reversed_expr=expression_scores(source/'expression.npz',rows)
    eligible=(rows.index<len(train))|pd.MultiIndex.from_frame(rows[KEY]).isin(pd.MultiIndex.from_frame(q.loc[q.partition=='revisit',KEY]))
    xp36,xpr36=expression_scores(ref36/'expression.npz',rows[eligible])
    expression_max_delta=float(max(np.max(abs(xp36-expr[eligible])),np.max(abs(xpr36-reversed_expr[eligible]))))
    assert expression_max_delta < 1e-13
    t=rows.task.eq('duration').to_numpy(dtype=float)[:,None]
    def predict(fit, indices):
        d,dr,_,_=trainer.archived.d_adapter(rows,fit)
        def kernel(test):
            return trainer.projected_kernels(d,dr,expr,reversed_expr,t,fit,test)['A']
        k=kernel(fit)
        k.flat[::len(fit)+1]+=len(fit)*0.3
        coef=solve(k, rows.y.iloc[fit].to_numpy(),assume_a='pos',check_finite=True)
        return kernel(indices)@coef
    inner=[]
    for (a,b), group in train.groupby(KEY,sort=True):
        if len(group)!=2: continue
        ix=group.reset_index().set_index('task').loc[TASKS,'index'].to_numpy()
        fit=np.flatnonzero(~train.a.isin([a,b])&~train.b.isin([a,b]))
        assert {a,b}.isdisjoint(set(train.a.iloc[fit])|set(train.b.iloc[fit]))
        rate,duration=predict(fit,ix)
        yr,yd=train.y.iloc[ix]
        inner.append(dict(a=a,b=b,train_count=len(fit),rate_score=rate,duration_score=duration,true_rate=yr,true_duration=yd))
    inner=pd.DataFrame(inner)
    assert len(inner)==52 and set(map(tuple,inner[KEY].values))==set(map(tuple,members.loc[members.partition=='development',KEY].values))
    gain=amp.learn_pair_count_gain(*amp.minimum_margin_line(inner))
    preds=predict(np.arange(len(train)),np.arange(len(train),len(rows))).reshape(-1,2)
    m=preds.mean(axis=1); c=(preds[:,0]-preds[:,1])/2
    q=q.assign(rate_base=preds[:,0],duration_base=preds[:,1],rate_score=m+gain*c,duration_score=m-gain*c,seen_parents=is_seen)
    inner.to_csv(out/'inner52.csv',index=False,float_format='%.17g')
    q.to_csv(out/'sealed92.csv',index=False,float_format='%.17g')
    provenance={'base':'Frozen historical 99 statistical rule, trained with original development labels','query':len(q),'train_rows':len(train),'train_unordered_pairs':len(trp),'train_genes':len(trgenes),'eligible_both_labeled_training_pairs':len(inner),'learned_gain':gain,'ridge':.3,'max_abs_original_36_vs_extended_p_coordinates':expression_max_delta,'pair_overlap_training':0,'union_36_test_genes_overlap_training':0,'56_query_with_exactly_one_training_gene':int((is_seen==1).sum()),'paired_in_earlier_static144':len(q),'current_query_labels_passed_to_fit':0,'input_sha256':{str(v.relative_to(p)):digest(v) for v in [source/'train.csv',source/'pairs.csv',source/'phenotypes.csv',source/'expression.npz',ref36/'test_pairs.csv',ref36/'expression.npz',ref36/'phenotype.csv']},'frozen_component_sha256':{str(v.relative_to(archived)):digest(v) for v in [archived/'archive/fit.py',archived/'archive/upstream/fit_pad.py',archived/'paired_objectives.py']},'forecast_sha256':digest(out/'sealed92.csv')}
    (out/'prediction_lock.json').write_text(json.dumps(provenance,indent=2)+'\n')
if __name__=='__main__': main()
