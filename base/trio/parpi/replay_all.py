"""Recompute all 11 historical v42 PARPi model rows, including the Fig. 6 kernel controls."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from fit import ALL_TASKS, ID, SR, read

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for flag in ('upstream','cache','results'):
        parser.add_argument('--'+flag,type=Path,required=True)
    args=parser.parse_args()
    base=args.cache/'studies'
    ext=base/'parpi_external_v1'
    full=base/'parpi_optimization_v2/results/frozen_full'
    r=args.upstream/'references/PARPi_v2/scores'
    source=args.upstream/'engine/studies/parpi_external_v1/code/score_frozen.py'
    spec=importlib.util.spec_from_file_location('frozen_parpi',source)
    original=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    ref=pd.concat([read(r/'metrics_by_direction.csv'),read(r/'metrics_mean_directions.csv')]).set_index(['batch','direction','group','model'])
    refcon=read(r/'paired_bootstrap_contrasts.csv').set_index(['batch','group','direction','candidate','comparator'])
    bank={}; computed=[]; contrasts=[]
    for batch,rep in ALL_TASKS:
        direction=f'D{rep}_Y{3-rep}'
        name=f'{batch}_{direction}'
        targets=read(ext/f'parp_data/{batch}/scoring_targets/test_targets.csv').set_index(ID).sort_index()
        preds=read(full/name/'predictions_mean.csv',usecols=ID+['model','prediction'])
        for p,mapping in {'external_converged':{'KEMF_b_raw_endpoint':'K_PMF_b_frozen_v1','EMF_b_raw_endpoint':'MF_b_frozen_v1'},'kernel':{'PaD':'PaD_v1','ordinary_joint':'ordinary_J_v1'}}.items():
            old=read(ext/f'results/{p}_{name}/predictions.csv',usecols=ID+['model','prediction'])
            old=old[old.model.isin(mapping)].copy()
            old['model']=old.model.map(mapping)
            preds=pd.concat([preds,old],ignore_index=True)
        table=preds.pivot(index=ID,columns='model',values='prediction').sort_index()
        assert table.index.equals(targets.index) and len(table.columns)==11 and np.isfinite(table).all().all()
        bank[(batch,direction)]=table.sub(targets[f'rep{3-rep}_target'],axis=0).pow(2)
    for batch in [2023,2022]:
        mean=(bank[(batch,'D1_Y2')]+bank[(batch,'D2_Y1')])/2
        for direction,panel in [('D1_Y2',bank[(batch,'D1_Y2')]),('D2_Y1',bank[(batch,'D2_Y1')]),('mean_two_directions',mean)]:
            for group,loss in panel.groupby(level='group'):
                for model,value in loss.mean().items():
                    published=float(ref.loc[(batch,direction,group,model),'mse'])
                    error=abs(value-published)
                    assert error<1e-14
                    computed.append(dict(batch=batch,direction=direction,group=group,model=model,n=len(loss),mse=value,v42_mse=published,absolute_error=error))
                if group!='primary_pair_test' or direction!='mean_two_directions':
                    continue
                boot,_=original.node_bootstrap_means(loss.to_numpy(),loss.index.get_level_values('hgnc_a'),loss.index.get_level_values('hgnc_b'))
                val=loss.mean()
                for col,model in enumerate(loss.columns):
                    if model==SR: continue
                    pct=100*(1-val[SR]/val[model])
                    lo,hi=np.quantile(100*(1-boot[:,loss.columns.get_loc(SR)]/boot[:,col]),[.025,.975])
                    prior=refcon.loc[(batch,group,direction,SR,model)]
                    e=max(abs(pct-prior.relative_mse_improvement_pct),abs(lo-prior.relative_ci95_low_pct),abs(hi-prior.relative_ci95_high_pct))
                    assert e<1.e-10
                    contrasts.append(dict(batch=batch,group=group,direction=direction,candidate=SR,comparator=model,relative_gain_pct=pct,lower95=lo,upper95=hi,max_abs_error=e))
    rows=pd.DataFrame(computed)
    assert len(rows)==len(ref)==198
    rows.to_csv(args.results/'v42_all_11_original_models.csv',index=False)
    pd.DataFrame(contrasts).to_csv(args.results/'v42_all_10_warm_contrasts.csv',index=False)
    print(json.dumps({'mse':len(rows),'max_abs_mse_error':max(rows.absolute_error),'paired_warm_contrasts':len(contrasts),'max_abs_pct_or_ci_error':max(i['max_abs_error'] for i in contrasts)}))
if __name__=='__main__':
    main()
