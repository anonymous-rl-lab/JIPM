#!/usr/bin/env python3
"""Validate or run the frozen shared-response model; never opens test labels."""
from pathlib import Path
import argparse,gc,hashlib,json,pickle,sys,time
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from common import WORK,SOURCE,dump,sha
from pad_shared import (apply_matched,build_basis,fit_with_basis,predict,swap_rows,
                        save_model,load_model,FeatureBank)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage',choices=['validate','full','resplit'],required=True)
    ap.add_argument('--year',type=int,required=True);ap.add_argument('--rep',type=int,required=True)
    ap.add_argument('--study',type=Path,default=SOURCE)
    ap.add_argument('--matched-dir',type=Path,default=WORK/'agents/measurement')
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--seeds',default='20281128,20281129,20281130')
    ap.add_argument('--split-file',type=Path);ap.add_argument('--freeze',type=Path,default=WORK/'protocol/algorithm_freeze.json')
    ap.add_argument('--ablations',action='store_true');ap.add_argument('--threads',type=int,default=2)
    args=ap.parse_args();out=args.output.resolve()
    if (out/'completion.json').exists():raise SystemExit('Preserve completed run.')
    out.mkdir(parents=True,exist_ok=True);started=time.monotonic()
    def log(event,**kw):print(json.dumps({'event':event,'seconds':round(time.monotonic()-started,2),**kw}),flush=True)
    code=Path(__file__).resolve().parent
    codefiles=[code/'run_integrated.py',code/'pad_shared.py',code/'common.py',*sorted((code/'vendor').glob('*.py'))]
    codes={str(p.relative_to(code)):sha(p) for p in codefiles}
    seeds=[int(x) for x in args.seeds.split(',')]
    assert len(seeds)>0 and len(seeds)==len(set(seeds)),'Repeated ensemble seed'
    if args.stage!='validate':
        freeze=json.loads(args.freeze.read_text());assert freeze['status']=='FROZEN_AFTER_TARGET_SMOKE'
        assert set(freeze['scientific_code_sha256'])==set(codes),'Frozen code inventory differs'
        assert seeds==freeze['landmark_seeds'],'Seed procedure differs from freeze'
        for name,digest in freeze['scientific_code_sha256'].items():
            assert sha(code/name)==digest,('Frozen source changed',name)
    data=args.study/'parp_data'/str(args.year)/'data'
    rows=pd.read_csv(data/'eligible_features.csv').sort_values('row_id').reset_index(drop=True)
    target=pd.read_csv(data/'development_targets.csv');assert set(target.group)<= {'train','development'}
    assert target.row_id.is_unique and set(target.row_id)==set(rows.loc[rows.group.isin(['train','development']),'row_id'])
    indexed=rows.set_index('row_id').loc[target.row_id]
    for name in ['pair_id','hgnc_a','hgnc_b','group']:
        assert np.array_equal(indexed[name].to_numpy(),target[name].to_numpy()),('Target identity differs',name)
    y=rows.row_id.map(target.set_index('row_id')[f'rep{3-args.rep}_target']).to_numpy(float)
    pool=np.flatnonzero(rows.group.isin(['train','development']))
    if args.stage=='validate':
        fit=np.flatnonzero(rows.group.eq('train'));query=np.flatnonzero(rows.group.eq('development'))
    elif args.stage=='full':
        assert args.split_file is None
        fit=pool;query=np.flatnonzero(~rows.group.isin(['train','development']))
    else:
        assert args.split_file is not None
        split=pd.read_csv(args.split_file);assert split.row_id.is_unique
        assert set(split.row_id)==set(rows.iloc[pool].row_id)
        roles=rows.row_id.map(split.set_index('row_id').role)
        fit=np.flatnonzero(roles.eq('train'));query=np.flatnonzero(roles.eq('evaluation'))
        assert len(fit)+len(query)==len(pool)
    assert np.isfinite(y[fit]).all() and not np.intersect1d(fit,query).size
    outer=np.flatnonzero(~rows.group.isin(['train','development']));assert np.isnan(y[outer]).all()
    matched=args.matched_dir/f'matched_features_{args.year}_D{args.rep}.npz'
    input_hashes={name:sha(data/name) for name in ['eligible_features.csv','development_targets.csv','gene_expression.npz','gene_quality.csv']}
    input_hashes['matched_features.npz']=sha(matched)
    if args.stage!='validate':
        job=f'{args.year}_D{args.rep}'
        assert input_hashes==freeze['input_hashes'][job],'Frozen input bytes differ'
        if args.stage=='resplit':assert sha(args.split_file) in freeze['approved_split_sha256'][str(args.year)].values(),'Unapproved split'
    rows=apply_matched(rows,matched,args.rep)
    gene_lambda=1. if (args.year,args.rep)==(2022,2) else 3.
    manifest={'stage':args.stage,'year':args.year,'input_rep':args.rep,'target_rep':3-args.rep,'n_fit':len(fit),'n_query':len(query),
              'fit_row_ids_sha256':hashlib.sha256(rows.iloc[fit].row_id.to_numpy('<i8').tobytes()).hexdigest(),
              'query_row_ids_sha256':hashlib.sha256(rows.iloc[query].row_id.to_numpy('<i8').tobytes()).hexdigest(),
              'code_sha256':codes,'source_files':{str(p):sha(p) for p in [data/'eligible_features.csv',data/'development_targets.csv',data/'gene_expression.npz',data/'gene_quality.csv',matched]},
              'test_targets_loaded':False,'gene_lambda':gene_lambda,'seeds':seeds}
    if args.stage!='validate':manifest['algorithm_freeze_sha256']=sha(args.freeze)
    if args.split_file:manifest['split_file_sha256']=sha(args.split_file)
    dump(out/'input_manifest.json',manifest)
    (out/'scientific_source').mkdir(exist_ok=True)
    for p in codefiles:
        dest=out/'scientific_source'/p.relative_to(code);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(p.read_bytes())
    predictions=[];diagnostics=[]
    with threadpool_limits(limits=args.threads):
        for seed in seeds:
            families=['J','D','additive','PaD_mix'] if args.ablations else ['J']
            for family in families:
                bank,F,w,pars,num=build_basis(data,rows,fit,args.rep,seed,family=family)
                log('basis_ready',seed=seed,family=family,rank=F.shape[1])
                specs=[('PaD_shared',2,True,True),('matched_no_L',0,True,True)] if family=='J' else [(f'matched_{family}',2,True,True)]
                if args.ablations and family=='J':specs += [('no_gene_context',2,False,True),('no_joint_residual',2,True,False)]
                for name,rank,context,has_kernel in specs:
                    model=fit_with_basis(rows,y,fit,bank,F if has_kernel else None,w if has_kernel else None,pars,
                        gene_lambda=gene_lambda,rank=rank,family=family,context=context,seed=seed)
                    pref=out/f'seed_{seed}'/family/name;save_model(pref,model,bank)
                    loaded=load_model(pref);p=predict(loaded,rows.iloc[query],bank,query)
                    assert np.isfinite(p).all()
                    # Check real legal-input queries spanning warm, bridge and cold, without loading their targets.
                    check=np.unique(np.r_[query[:64],*[np.flatnonzero(rows.group.eq(g))[:32] for g in ['strict_gene_test','bridge_secondary_only']]])
                    pc=predict(loaded,rows.iloc[check],bank,check)
                    ps=predict(loaded,swap_rows(rows.iloc[check],args.rep),bank,check,swap_kernel=True)
                    swap_error=float(np.max(abs(pc-ps)));assert np.isfinite(pc).all() and swap_error<1e-7
                    rec={**model['diagnostics'],'model':name,'seed':seed,'kernel_family':model['kernel_family'],'kernel_rank':num['rank'] if has_kernel else 0,
                         'query_swap_max_abs':swap_error,'model_sha256':sha(str(pref)+'.npz')}
                    if args.stage in ['validate','resplit']:rec['evaluation_mse']=float(np.mean((p-y[query])**2))
                    diagnostics.append(rec);log('model_complete',model=name,seed=seed,mse=rec.get('evaluation_mse'),swap=swap_error)
                    frame=rows.iloc[query][['row_id','pair_id','hgnc_a','hgnc_b','group']].copy()
                    frame['model']=name;frame['prediction']=p;frame['seed']=seed;frame['year']=args.year;frame['input_rep']=args.rep
                    predictions.append(frame)
                    dump(out/'diagnostics.json',diagnostics)
                del bank,F,w;gc.collect()
    table=pd.concat(predictions,ignore_index=True);table.to_csv(out/'predictions_by_seed.csv',index=False)
    identity=['row_id','pair_id','hgnc_a','hgnc_b','group','model','year','input_rep']
    mean=table.groupby(identity,sort=False,as_index=False).prediction.mean();mean.to_csv(out/'predictions_mean.csv',index=False)
    assert codes=={str(p.relative_to(code)):sha(p) for p in codefiles},'Scientific code changed while running'
    summary={'status':'COMPLETE','stage':args.stage,'test_targets_loaded':False,'fit_pairs':len(fit),'query_pairs':len(query),
             'models':sorted(table.model.unique()),'seeds':seeds,'fits':len(diagnostics),'seconds':time.monotonic()-started,
             'input_manifest_sha256':sha(out/'input_manifest.json'),'predictions_sha256':sha(out/'predictions_mean.csv')}
    dump(out/'completion.json',summary);log('complete',**summary)

if __name__=='__main__':main()
