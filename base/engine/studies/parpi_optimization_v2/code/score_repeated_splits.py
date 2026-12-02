#!/usr/bin/env python3
"""Score the completed, fixed-procedure warm-pair repeat matrix without old test labels."""
from pathlib import Path
import argparse,hashlib,json,sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
IDS=['pair_id','hgnc_a','hgnc_b']

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=ROOT)
    ap.add_argument('--study',type=Path,default=ROOT.parent/'pad_external_v1_work')
    ap.add_argument('--output',type=Path,default=ROOT/'reports/repeated_splits')
    args=ap.parse_args();root=args.root;out=args.output
    if (out/'completion.json').exists():raise SystemExit('Preserve completed scores.')
    out.mkdir(parents=True,exist_ok=True)
    freeze_path=root/'protocol/algorithm_freeze.json';freeze=json.loads(freeze_path.read_text())
    sources={str(freeze_path):sha(freeze_path),str(Path(__file__)):sha(__file__)}
    spec_path=root/'agents/lowrank/fixed_external_runner_spec.json'
    assert sha(spec_path)==freeze['external_baselines']['specification_sha256']
    spec=json.loads(spec_path.read_text());sources[str(spec_path)]=sha(spec_path)
    metrics=[];seeds=[];pair_tables=[]
    for year in [2023,2022]:
        target_path=args.study/f'parp_data/{year}/data/development_targets.csv'
        for rep in [1,2]:assert sha(target_path)==freeze['input_hashes'][f'{year}_D{rep}']['development_targets.csv']
        target=pd.read_csv(target_path).set_index('row_id');sources[str(target_path)]=sha(target_path)
        assert set(target.group)<= {'train','development'} and target.index.is_unique
        for split_seed in freeze['repeated_split_seeds']:
            split_path=root/f'protocol/repeated_splits/{year}_split_{split_seed}.csv'
            assert sha(split_path)==freeze['approved_split_sha256'][str(year)][str(split_seed)]
            sources[str(split_path)]=sha(split_path);split=pd.read_csv(split_path)
            wanted=split.loc[split.role.eq('evaluation'),'row_id'].to_numpy()
            for rep in [1,2]:
                job=f'{year}_D{rep}_Y{3-rep}_split_{split_seed}'
                new=root/'results/frozen_resplit'/job
                old=root/'agents/lowrank/results/frozen_resplits'/job
                comp=json.loads((new/'completion.json').read_text());assert comp['status']=='COMPLETE'
                manifest=json.loads((new/'input_manifest.json').read_text())
                assert manifest['algorithm_freeze_sha256']==sha(freeze_path)
                assert manifest['split_file_sha256']==sha(split_path)
                assert manifest['seeds']==freeze['landmark_seeds'] and not manifest['test_targets_loaded']
                assert manifest['code_sha256']==freeze['scientific_code_sha256']
                assert sha(new/'predictions_mean.csv')==comp['predictions_sha256']
                external_completion=json.loads((old/'completion.json').read_text());assert external_completion['complete']
                assert sha(old/'predictions.csv')==external_completion['predictions_sha256_before_scoring']
                external_manifest=json.loads((old/'manifest.json').read_text())
                assert external_manifest['runner_sha256']==freeze['external_baselines']['runner_sha256']
                assert external_manifest['split_file_sha256']==sha(split_path)
                assert external_manifest['source_sha256']==spec['source_sha256']
                # The external runner records an output hash for its exact split file.
                own_split=pd.read_csv(old/'split.csv').sort_values('row_id').reset_index(drop=True)
                assert own_split.equals(split.sort_values('row_id').reset_index(drop=True))
                for directory,names in [(new,['completion.json','input_manifest.json','diagnostics.json','predictions_mean.csv','predictions_by_seed.csv']),
                                        (old,['completion.json','manifest.json','predictions.csv','scores.csv','split.csv'])]:
                    for name in names:
                        p=directory/name
                        sources[str(p)]=sha(p)
                truth=target.loc[wanted];y=truth[f'rep{3-rep}_target'].to_numpy(float)
                common={'year':year,'input_rep':rep,'target_rep':3-rep,'split_seed':split_seed,'n_evaluation':len(wanted)}
                frame=truth[IDS+['group']].reset_index();frame['year']=year;frame['input_rep']=rep;frame['split_seed']=split_seed;frame['target']=y
                values={}
                for path,required in [(new/'predictions_mean.csv',{'PaD_shared','matched_no_L'}),(old/'predictions.csv',{'MF_b','KPMF_b'})]:
                    p=pd.read_csv(path);assert set(p.model)==required
                    for name,g in p.groupby('model',sort=False):
                        assert g.row_id.is_unique and set(g.row_id)==set(wanted)
                        g=g.set_index('row_id').loc[wanted]
                        for key in IDS:assert np.array_equal(g[key].to_numpy(),truth[key].to_numpy()),(job,name,key)
                        if 'group' in g:assert np.array_equal(g.group.to_numpy(),truth.group.to_numpy())
                        else:assert np.array_equal(g.original_group.to_numpy(),truth.group.to_numpy())
                        pred=g.prediction.to_numpy(float);assert np.isfinite(pred).all()
                        values[name]=float(np.mean((pred-y)**2));frame[name]=pred
                        metrics.append({**common,'model':name,'mse':values[name],'mae':float(np.mean(abs(pred-y)))})
                by_seed=pd.read_csv(new/'predictions_by_seed.csv')
                assert set(by_seed.seed)==set(freeze['landmark_seeds'])
                for (name,seed),g in by_seed.groupby(['model','seed'],sort=False):
                    assert g.row_id.is_unique and set(g.row_id)==set(wanted)
                    p=g.set_index('row_id').loc[wanted].prediction.to_numpy(float)
                    mse=float(np.mean((p-y)**2))
                    seeds.append({**common,'model':name,'landmark_seed':int(seed),'mse':mse,
                                  'gain_vs_KPMF_percent':100*(1-mse/values['KPMF_b'])})
                pair_tables.append(frame)
    table=pd.DataFrame(metrics);table.to_csv(out/'metrics_by_split_direction.csv',index=False)
    seed_table=pd.DataFrame(seeds);seed_table.to_csv(out/'metrics_by_split_direction_seed.csv',index=False)
    wide=table.pivot(index=['year','input_rep','split_seed'],columns='model',values='mse').reset_index()
    for name in ['PaD_shared','matched_no_L','MF_b']:
        wide[f'{name}_gain_vs_KPMF_percent']=100*(1-wide[name]/wide.KPMF_b)
    wide['L_increment_percent']=100*(1-wide.PaD_shared/wide.matched_no_L)
    wide.to_csv(out/'comparisons_by_split_direction.csv',index=False)
    both=table.groupby(['year','split_seed','model'],as_index=False).mse.mean()
    b=both.pivot(index=['year','split_seed'],columns='model',values='mse').reset_index()
    b['PaD_shared_gain_vs_KPMF_percent']=100*(1-b.PaD_shared/b.KPMF_b)
    b['L_increment_percent']=100*(1-b.PaD_shared/b.matched_no_L)
    b.to_csv(out/'comparisons_mean_directions.csv',index=False)
    # Lossless CSV for audit; release code may package this through an exact binary codec.
    pd.concat(pair_tables,ignore_index=True).to_csv(out/'per_pair_predictions_and_targets.csv',index=False)
    summary=[]
    for (year,rep),g in wide.groupby(['year','input_rep']):
        gain=g.PaD_shared_gain_vs_KPMF_percent
        summary.append({'year':int(year),'input_rep':int(rep),'n_splits':len(g),
                        'KPMF_mse_mean':float(g.KPMF_b.mean()),'PaD_shared_mse_mean':float(g.PaD_shared.mean()),
                        'gain_ratio_of_mean_mse_percent':float(100*(1-g.PaD_shared.mean()/g.KPMF_b.mean())),
                        'gain_mean_percent':float(gain.mean()),'gain_min_percent':float(gain.min()),'gain_max_percent':float(gain.max()),
                        'wins':int((gain>0).sum()),'passes_5_percent':int((gain>=5).sum()),
                        'lowrank_improvements':int((g.L_increment_percent>0).sum()),
                        'L_increment_mean_percent':float(g.L_increment_percent.mean())})
    write(out/'summary.json',{'status':'COMPLETE','frozen_model':freeze['version'],'four_task_summary':summary,
                            'n_task_splits':len(wide),'wins':int((wide.PaD_shared_gain_vs_KPMF_percent>0).sum()),
                            'passes_5_percent':int((wide.PaD_shared_gain_vs_KPMF_percent>=5).sum()),
                            'n_main_seed_runs':int(seed_table.model.eq('PaD_shared').sum()),
                            'main_seed_passes_5_percent':int(((seed_table.model.eq('PaD_shared'))&(seed_table.gain_vs_KPMF_percent>=5)).sum()),
                            'target_access':'Original train/development pool only; no old outer test labels.',
                            'scope':'Fixed-procedure resplit robustness. Folds overlap and are not independent biological replicates. No p-value or CI treating 20 folds or 60 seeds as independent samples.'})
    write(out/'scoring_input_sha256.json',sources)
    write(out/'completion.json',{'status':'COMPLETE','outputs_sha256':{p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.name!='completion.json'}})
    print((out/'summary.json').read_text())

if __name__=='__main__':main()
