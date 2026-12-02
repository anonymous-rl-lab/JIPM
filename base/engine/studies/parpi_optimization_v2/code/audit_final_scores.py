#!/usr/bin/env python3
"""Independent direct-CSV identity joins and point-score verification."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=ROOT);ap.add_argument('--study',type=Path,default=ROOT.parent/'pad_external_v1_work');args=ap.parse_args()
    root=args.root;study=args.study;sc=root/'results/frozen_v2_scores'
    assert (sc/'scoring_completion.json').exists()
    official=pd.read_csv(sc/'metrics_by_direction.csv',float_precision='round_trip')
    averaged=pd.read_csv(sc/'metrics_mean_directions.csv',float_precision='round_trip')
    mapping={'K_PMF_b_frozen_v1':'KEMF_b_raw_endpoint','MF_b_frozen_v1':'EMF_b_raw_endpoint','PaD_v1':'PaD','ordinary_J_v1':'ordinary_joint'}
    checks=[];sources={};max_ensemble=0.
    for year in [2023,2022]:
        tp=study/f'parp_data/{year}/scoring_targets/test_targets.csv';targets=pd.read_csv(tp,float_precision='round_trip').set_index('row_id')
        assert targets.index.is_unique;sources[str(tp)]=sha(tp)
        for rep in [1,2]:
            job=f'{year}_D{rep}_Y{3-rep}'
            npth=root/'results/frozen_full'/job/'predictions_mean.csv';spth=npth.with_name('predictions_by_seed.csv')
            new=pd.read_csv(npth,float_precision='round_trip');seeds=pd.read_csv(spth,float_precision='round_trip');sources[str(npth)]=sha(npth);sources[str(spth)]=sha(spth)
            check_mean=seeds.groupby(['model','row_id']).prediction.mean()
            saved=new.set_index(['model','row_id']).prediction
            max_ensemble=max(max_ensemble,float(np.max(abs(saved-check_mean.reindex(saved.index)))))
            tables=[new]
            for typ,names in [('kernel',['PaD_v1','ordinary_J_v1']),('external_converged',['K_PMF_b_frozen_v1','MF_b_frozen_v1'])]:
                p=study/'results'/f'{typ}_{job}'/'predictions.csv';t=pd.read_csv(p,float_precision='round_trip');sources[str(p)]=sha(p)
                t=t[t.model.isin([mapping[n] for n in names])].copy();t['model']=t.model.map({mapping[n]:n for n in names});tables.append(t)
            for t in tables:
                for model,f in t.groupby('model',sort=False):
                    assert f.row_id.is_unique and set(f.row_id)==set(targets.index)
                    f=f.set_index('row_id').loc[targets.index]
                    for key in ['pair_id','hgnc_a','hgnc_b','group']:assert np.array_equal(f[key].to_numpy(),targets[key].to_numpy())
                    residual=f.prediction.to_numpy()-targets[f'rep{3-rep}_target'].to_numpy()
                    for group in ['primary_pair_test','strict_gene_test','bridge_secondary_only']:
                        mask=targets.group.eq(group).to_numpy();mse=float(np.mean(residual[mask]**2));mae=float(np.mean(abs(residual[mask])))
                        match=official[official.batch.eq(year)&official.input_rep.eq(rep)&official.model.eq(model)&official.group.eq(group)]
                        assert len(match)==1
                        checks.append({'year':year,'input_rep':rep,'model':model,'group':group,'mse':mse,'mae':mae,'mse_error':abs(mse-float(match.iloc[0].mse)),'mae_error':abs(mae-float(match.iloc[0].mae))})
    check=pd.DataFrame(checks);errors=[]
    for (year,group,model),f in check.groupby(['year','group','model']):
        assert set(f.input_rep)=={1,2};match=averaged[averaged.batch.eq(year)&averaged.group.eq(group)&averaged.model.eq(model)]
        assert len(match)==1;errors.append(abs(float(f.mse.mean())-float(match.iloc[0].mse)))
    assert check.mse_error.max()<1e-12 and check.mae_error.max()<1e-12 and max(errors)<1e-12 and max_ensemble<1e-12
    out=root/'audits';out.mkdir(exist_ok=True);check.to_csv(out/'independent_point_scores.csv',index=False)
    record={'status':'PASS','direction_model_group_checks':len(check),'two_direction_checks':len(errors),
            'max_direction_mse_abs_error':float(check.mse_error.max()),'max_direction_mae_abs_error':float(check.mae_error.max()),
            'max_mean_direction_mse_abs_error':max(errors),'max_seed_ensemble_abs_error':max_ensemble,
            'identity_columns':['row_id','pair_id','hgnc_a','hgnc_b','group'],'all_rows_included':True,'score_code_imported':False,
            'source_files_sha256':sources,'independent_audit_code_sha256':sha(__file__)}
    (out/'independent_point_score_audit.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps({k:v for k,v in record.items() if k!='source_files_sha256'}))
if __name__=='__main__':main()
