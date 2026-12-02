"""Reconstruct the two sealed nominees and outcome-free predicted rho differences."""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

PAIR=['anchor_id','partner_id']
ID=['anchor_id','anchor','partner_id','partner','pair_id']
TASK=['scope','source_year','target_year','input_rep']
USECOLS=['hgnc_a','hgnc_b','group','pair_id']

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read_features(z,source,cols=None):
    path=f'jipm_top3/inputs/features_{source}.csv.gz'
    with z.open(path) as raw:
        return pd.read_csv(raw,compression='gzip',usecols=cols,float_precision='round_trip')

def write(frame,path):
    # Stable compressed bytes independent of the current time.
    frame.to_csv(path,index=False,float_format='%.17g',compression={'method':'gzip','mtime':0})

def make_pool(src,other_keys,reps):
    if len(reps)==2:
        common=src.groupby(PAIR).size().rename('own').to_frame().join(
            other_keys.groupby(PAIR).size().rename('other'),how='inner')
        keys=common.loc[common.own.eq(2)&common.other.eq(2)].reset_index()[PAIR]
        p=src.merge(keys,on=PAIR,validate='many_to_one').groupby(ID,as_index=False)[['full','single']].mean()
    else:
        p=src.loc[src.input_rep.eq(reps[0]),ID+['full','single']].copy()
    p=p.sort_values(PAIR).reset_index(drop=True)
    p['pool_size']=p.groupby('anchor_id').partner_id.transform('size')
    p=p[p.pool_size.ge(10)].reset_index(drop=True)
    assert not p.duplicated(PAIR).any()
    for col in ['full','single']:
        p[col+'_rank']=p.groupby('anchor_id')[col].rank(method='first').astype(int)
    p['shortlisted']=p.full_rank.le(3)|p.single_rank.le(3)
    return p

def predict_raw(train,model,genes,rep,params,pool,singles,setup):
    rank,lam,w=params
    fit=model.fit_hist(train,genes,rep,lam)[rank]
    a,b,*_=setup
    return (1-w)*model.single_prior(pool,singles)+w*fit[a,b]

def panels(src,other_keys,package,model,source,configs):
    train_path=package/'inputs'/f'base_train_{source}.csv.gz'
    single_path=package/'inputs'/'partner_singles.csv'
    registry=pd.read_csv(train_path,usecols=USECOLS)
    assert set(registry.group)<={'train','development'} and registry.pair_id.is_unique
    excluded=set(src.pair_id)|set(other_keys.pair_id)
    assert not (set(registry.pair_id)&excluded)
    genes=pd.Index(sorted(set(registry.hgnc_a)|set(registry.hgnc_b)|set(src.anchor_id)|set(src.partner_id)))
    halves=registry.pair_id.map(lambda s: int(hashlib.sha256(('half-v1|'+s).encode()).hexdigest(),16)%2)
    all_candidates=[]
    pair_choices=[]
    split_counts=halves.value_counts().sort_index().to_list()
    # Genuine culture-level training measurements are known on separate source
    # combinations. The assay-based probe never reads a second query measurement.
    cross_rank,cross_lam,cross_w=configs[(1,2)]
    assert cross_w == 1.
    bio_fits={}
    for r in (1,2):
        src_train=pd.read_csv(train_path,usecols=USECOLS+[f'rho{r}'],float_precision='round_trip')
        bio_fits[r]=model.fit_hist(src_train,genes,r,cross_lam)[cross_rank]
    for reps in [(1,2),(1,),(2,)]:
        is_cross=len(reps)==2
        pool=make_pool(src,other_keys,reps)
        ix=model.setup(pool,genes)
        # Only the needed training-outcome columns are exposed to this task.
        train=pd.read_csv(train_path,usecols=USECOLS+[f'rho{i}' for i in reps],float_precision='round_trip')
        assert train.pair_id.equals(registry.pair_id)
        params=configs[reps]
        fits={}
        for rep in reps:
            singles=model.observed_parent(source,rep,single_path)
            fits[rep]=predict_raw(train,model,genes,rep,params,pool,singles,ix)
        a,b,*_=ix
        probe1=bio_fits[1][a,b];probe2=bio_fits[2][a,b]
        probe_type='two_disjoint_pair_source_training_assay_replicates'
        if is_cross:
            assert np.allclose(probe1,fits[1],atol=1e-12) and np.allclose(probe2,fits[2],atol=1e-12)
            half1=np.nan;half2=np.nan
        else:
            rep=reps[0]
            half1,half2=[predict_raw(train.loc[halves.eq(half)],model,genes,rep,params,pool,singles,ix) for half in [0,1]]
        p=pool.copy()
        p['base_pred1']=probe1;p['base_pred2']=probe2
        p['half1']=half1; p['half2']=half2
        p['base_full1']=fits[reps[0]]; p['base_full2']=fits[reps[-1]]
        groups=p.groupby('anchor_id')
        rr=[groups['base_full1'].rank(method='first'),groups['base_full2'].rank(method='first')]
        p['base_worst_rank']=np.maximum(*rr).astype(int)
        p['base_sum_rank']=(rr[0]+rr[1]).astype(int)
        p['eq_rank_sum']=p.full_rank+p.single_rank
        p['scope']='cross' if is_cross else 'within'
        p['source_year']=source;p['target_year']=4045-source if is_cross else source
        p['input_rep']=0 if is_cross else reps[0]
        p['probe_type']=probe_type
        e=p.sort_values(['anchor_id','eq_rank_sum','full_rank','partner_id']).drop_duplicates('anchor_id')
        b=p[p.shortlisted].sort_values(['anchor_id','base_worst_rank','base_sum_rank','full_rank','partner_id']).drop_duplicates('anchor_id')
        se=p[p.shortlisted].sort_values(['anchor_id','eq_rank_sum','full_rank','partner_id']).drop_duplicates('anchor_id')
        assert (not is_cross or e.shortlisted.all()) and b.shortlisted.all()
        common=['anchor_id','anchor','pool_size',*TASK,'probe_type']
        vals=['partner_id','partner','pair_id','shortlisted','base_pred1','base_pred2','base_full1','base_full2','half1','half2']
        cols={'partner_id':'id','partner':'partner','pair_id':'pair_id','shortlisted':'in_shortlist','base_pred1':'pred1','base_pred2':'pred2','base_full1':'full1','base_full2':'full2','half1':'half1','half2':'half2'}
        def selected_rows(t,alias):
            return t[common+vals].rename(columns={c:alias+'_'+cols[c] for c in vals})
        out=selected_rows(e,'equal').merge(selected_rows(b,'base'),on=common,validate='one_to_one')
        out=out.merge(selected_rows(se,'short_equal'),on=common,validate='one_to_one')
        out['eq_pred1']=out.equal_pred1;out['eq_pred2']=out.equal_pred2
        out['half_d1']=out.equal_half1-out.base_half1;out['half_d2']=out.equal_half2-out.base_half2
        out['d1']=out.equal_pred1-out.base_pred1;out['d2']=out.equal_pred2-out.base_pred2
        out['dmean']=(out.d1+out.d2)/2
        out['dsd']=(out.d1-out.d2).abs()/np.sqrt(2.)
        out['full_diff']=(out.equal_full1+out.equal_full2-out.base_full1-out.base_full2)/2
        out['disagree']=out.equal_id.ne(out.base_id)
        assert (out.loc[~out.disagree,['d1','d2','dmean','dsd']]==0).all().all()
        assert np.isfinite(out[['d1','d2','dsd','dmean','full_diff']]).all().all()
        pair_choices.append(out);all_candidates.append(p)
    return pd.concat(all_candidates).sort_values(TASK+PAIR),pd.concat(pair_choices).sort_values(TASK+['anchor_id']),dict(base_n=len(registry),blocked_n=len(excluded),blocked_overlap=0,within_source_half_sizes=split_counts,base_train_sha=digest(train_path))

def run(package,out,source):
    out.mkdir(parents=True,exist_ok=True)
    model_path=package/'base_prior'/'train.py'
    spec=importlib.util.spec_from_file_location('base_parpi_train',model_path); model=importlib.util.module_from_spec(spec);spec.loader.exec_module(model)
    receipt=json.loads((package/'expected'/'base_prior'/'seal.json').read_text())
    assert digest(model_path)==receipt['model_sha256']
    configs={ast.literal_eval(k):v for k,v in receipt[str(source)]['settings'].items()}
    with ZipFile(package/'inputs'/'nomination_panel.zip') as z:
        src=read_features(z,source)
        other_keys=read_features(z,4045-source,PAIR+['pair_id'])
    assert set(src.columns)==set(['batch','input_rep',*ID,'full','single']) and src.batch.eq(source).all()
    ca,fe,audit=panels(src,other_keys,package,model,source,configs)
    path=out/f'features_{source}.csv.gz'
    cpath=out/f'candidates_{source}.csv.gz'
    write(ca,cpath);write(fe,path)
    seals=dict(source=source,pcfg=receipt[str(source)]['settings'],features_sha256=digest(path),candidates_sha256=digest(cpath),
               source_task_columns=['full and single for permitted query repeats','rho1/rho2 separately on disjoint source base training pairs only','single-repeat original settings for R1/R2 focal proposals; both source training reps for reliability'],opposite_columns=PAIR+['pair_id'],
               per_task=fe.groupby(['scope','input_rep']).agg(n=('anchor_id','size'),disagreements=('disagree','sum')).reset_index().to_dict('records'),
               **audit)
    (out/f'feature_receipt_{source}.json').write_text(json.dumps(seals,indent=2)+'\n')
    print(json.dumps(seals))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--package',required=True,type=Path);parser.add_argument('--out',required=True,type=Path);parser.add_argument('--source',type=int,required=True,choices=(2022,2023));args=parser.parse_args()
    with threadpool_limits(limits=1):run(args.package,args.out,args.source)
