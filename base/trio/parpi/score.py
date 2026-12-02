"""Score archived PARPi endpoints and a previously sealed reuse of the fitted components."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from fit import ALL_TASKS, GROUPS, ID, NOL, SR, digest, get_models, read

MODELS = ['legacy_prediction','no_L_prediction','kpmf_prediction','treated_prediction']
REF = [SR,NOL,'K_PMF_b_frozen_v1']

def calculate_losses(df):
    return np.square(df[MODELS].to_numpy()-df.target.to_numpy()[:,None])

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream',type=Path,required=True)
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--results',type=Path,required=True)
    args = parser.parse_args()
    results, upstream, cache = args.results, args.upstream, args.cache
    seal = json.loads((results/'prediction_seal.json').read_text())
    predfile = results/'predictions.csv.gz'
    assert digest(predfile)==seal['prediction_sha256']
    archive = cache/'studies'
    frozen = archive/'parpi_optimization_v2/results/frozen_full'
    external = archive/'parpi_external_v1'
    refpath=upstream/'references/PARPi_v2/scores'
    metrics = read(refpath/'metrics_by_direction.csv').query('cohort=="full_RNA100"')
    pooled = read(refpath/'metrics_mean_directions.csv').query('cohort=="full_RNA100"')
    metrics=pd.concat([metrics,pooled],ignore_index=True).set_index(['batch','group','direction','model'])
    src=upstream/'engine/studies/parpi_external_v1/code/score_frozen.py'
    spec=importlib.util.spec_from_file_location('official_parpi_scoring',src)
    original=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    bank=read(predfile)
    assert len(bank)==seal['n'] and not bank.duplicated(['batch','direction','pair_id']).any()
    panels=[]; seeds=[]
    for batch,rep in ALL_TASKS:
        direction=f'D{rep}_Y{3-rep}'
        task=f'{batch}_{direction}'
        pred=bank[bank.batch.eq(batch)&bank.direction.eq(direction)].copy()
        original_mean=get_models(frozen/task/'predictions_mean.csv')
        by_seed=read(frozen/task/'predictions_by_seed.csv',usecols=['row_id','model','seed','prediction'])
        by_seed=by_seed[by_seed.model.isin([SR,NOL])]
        assert not by_seed.duplicated(['row_id','model','seed']).any()
        nseeds=by_seed.groupby(['row_id','model']).size()
        assert nseeds.eq(3).all()
        means=by_seed.groupby(['row_id','model']).prediction.mean().unstack()
        err=float(np.max(np.abs(means[[SR,NOL]].to_numpy()-original_mean.set_index('row_id').loc[means.index,[SR,NOL]].to_numpy())))
        assert err<1.e-13
        check=pred.merge(original_mean,on=ID,validate='1:1')
        assert len(check)==len(pred) and (check[SR]==check.legacy_prediction).all() and (check[NOL]==check.no_L_prediction).all()
        seeds.append(dict(batch=batch,direction=direction,rows=len(pred),seeds=','.join(map(str,sorted(by_seed.seed.unique()))),maximum_prediction_error=err))
        targets=read(external/f'parp_data/{batch}/scoring_targets/test_targets.csv')
        assert set(pred.row_id)==set(targets.row_id)
        pred=pred.merge(targets[[*ID,'gene_a','gene_b',f'rep{3-rep}_target']],on=ID,validate='1:1').rename(columns={f'rep{3-rep}_target':'target'})
        kpmf=read(external/f'results/external_converged_{task}/predictions.csv')
        kpmf=kpmf[kpmf.model.eq('KEMF_b_raw_endpoint')]
        pred=pred.merge(kpmf[[*ID,'prediction']],on=ID,validate='1:1').rename(columns={'prediction':'kpmf_prediction'})
        assert len(pred)==len(targets) and np.isfinite(pred[MODELS+['target']]).all().all()
        pred['gain_vs_old_squared_error']=(pred.legacy_prediction-pred.target)**2-(pred.treated_prediction-pred.target)**2
        panels.append(pred)
    frame=pd.concat(panels,ignore_index=True)
    frame.to_csv(results/'pairs_evaluated.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    summaries=[];top=[];checks=[];reference_errors=[]
    for (batch,group),df in frame.groupby(['batch','group'],sort=False):
        reps=[df[df.direction.eq(k)].sort_values('pair_id').reset_index(drop=True) for k in ['D1_Y2','D2_Y1']]
        assert reps[0][ID].equals(reps[1][ID])
        g=reps[0]
        losses=[calculate_losses(z) for z in reps]
        tensor=np.column_stack([losses[0],losses[1],(losses[0]+losses[1])/2])
        boot,diag=original.node_bootstrap_means(tensor,g.hgnc_a,g.hgnc_b)
        checks.append(dict(batch=int(batch),group=group,draws=diag['retained_valid_draws'],nodes=diag['n_gene_nodes'],n=len(g),seed=diag['seed'],multiplicities_sha256=diag['attempted_multiplicities_sha256']))
        for step,direction in enumerate(['D1_Y2','D2_Y1','mean_two_directions']):
            val=tensor[:,4*step:4*(step+1)]
            old,nol,kpmf,new=val.mean(axis=0)
            pold,pnol,pk,pnew=boot[:,4*step:4*(step+1)].T
            published=[metrics.loc[(batch,group,direction,k),'mse'] for k in REF]
            diff=np.max(np.abs(np.asarray(published)-[old,nol,kpmf]))
            reference_errors.append(float(diff))
            assert diff<1.e-14
            pct=100*(1-pnew/pold)
            lo,hi=np.quantile(pct,[.025,.975])
            row=dict(batch=batch,group=group,direction=direction,n=len(g),old_mse=old,no_L_mse=nol,kpmf_mse=kpmf,new_mse=new,delta_mse_old_minus_new=old-new,
                     new_vs_old_pct=100*(1-new/old),new_vs_old_lower95_pct=lo,new_vs_old_upper95_pct=hi,
                     old_vs_kpmf_pct=100*(1-old/kpmf),new_vs_kpmf_pct=100*(1-new/kpmf),old_vs_no_L_pct=100*(1-old/nol),
                     improved=int(sum(val[:,0]>val[:,3])),worse=int(sum(val[:,0]<val[:,3])),equal=int(sum(val[:,0]==val[:,3])))
            summaries.append(row)
            z=g[['pair_id','gene_a','gene_b']].copy()
            z['old_loss']=val[:,0];z['new_loss']=val[:,3];z['old_minus_new']=z.old_loss-z.new_loss
            for side,edges in [('improved',z[z.old_minus_new.gt(0)].nlargest(5,'old_minus_new')),('worse',z[z.old_minus_new.lt(0)].nsmallest(5,'old_minus_new'))]:
                for rank,r in enumerate(edges.itertuples(index=False),1):
                    top.append(dict(batch=batch,group=group,direction=direction,change=side,rank=rank,**r._asdict()))
    scores=pd.DataFrame(summaries)
    scores.to_csv(results/'metrics.csv',index=False)
    pd.DataFrame(top).to_csv(results/'extreme_pairs.csv',index=False)
    pd.DataFrame(seeds).to_csv(results/'three_seed_replay.csv',index=False)
    pd.DataFrame(checks).to_csv(results/'bootstrap_checks.csv',index=False)
    audit=dict(sealed_predictions_sha256=seal['prediction_sha256'],rows_scored=len(frame),original_mse_replayed=3*len(summaries),
               max_abs_discrepancy_any_original_mse=max(reference_errors),max_seed_mean_discrepancy=max(s['maximum_prediction_error'] for s in seeds),
               bootstrap_scope='Original 2,000-draw gene-node bootstrap, conditional on fixed fitted predictors; two directions share draw weights.',
               scientific_base_model_refit=False)
    (results/'score_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(scores[['batch','group','direction','old_mse','new_mse','new_vs_old_pct','new_vs_old_lower95_pct','new_vs_old_upper95_pct','new_vs_kpmf_pct']].to_string(index=False))

if __name__ == '__main__':
    main()
