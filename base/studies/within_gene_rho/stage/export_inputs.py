"""Prepare input-replicate untreated normalization for frozen treated-pair predictions.
Usage: python export_inputs.py <parp_data> <frozen_v2_scores> <output directory>
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

data, closed, out = map(Path, sys.argv[1:])
out.mkdir(parents=True, exist_ok=True)
all_scores, audit_control = [], []
for year, count in [('2023',6258),('2022',6486)]:
    features = pd.read_csv(data / year / 'data/eligible_features.csv', float_precision='round_trip')
    features = features.query('group == "primary_pair_test"').set_index('pair_id',verify_integrity=True)
    with np.load(closed / f'pairwise_predictions_losses_{year}.npz') as z:
        mask = z['group']=='primary_pair_test'
        ids = z['pair_id'][mask]
        assert count==len(set(ids))==len(features)==len(ids) and set(ids)==set(features.index)
        features=features.loc[ids]
        for i, direction in enumerate(z['directions']):
            rep1,rep2 = {'D1_Y2':(1,2),'D2_Y1':(2,1)}[direction]
            frame = features[['gene_a','gene_b','hgnc_a','hgnc_b']].reset_index()
            frame['batch']=int(year)
            frame['direction']=direction
            frame['input_rep']=rep1
            frame['target_rep']=rep2
            frame['ut_input']=features[f'rep{rep1}_ut_ab'].to_numpy()
            for short, key in [('sr','PaD_shared'),('kpmf','K_PMF_b_frozen_v1')]:
                idx,=np.flatnonzero(z['models']==key)
                pred=z['prediction'][i,mask,idx]
                frame[f'{short}_treated_prediction']=pred
                frame[f'{short}_rho_rankscore']=pred-frame['ut_input']
            assert np.isfinite(frame.select_dtypes('number')).all().all()
            all_scores.append(frame)
            observed=frame[['batch','direction','pair_id','hgnc_a','hgnc_b','gene_a','gene_b']].copy()
            observed['ut_evaluation_only']=features[f'rep{rep2}_ut_ab'].to_numpy()
            observed['treated_evaluation_only']=z['target'][i,mask]
            observed['reconstructed_difference_before_author_scaling']=observed['treated_evaluation_only']-observed['ut_evaluation_only']
            audit_control.append(observed)
pd.concat(all_scores,ignore_index=True).to_csv(out/'frozen_scores.csv.gz',index=False)
pd.concat(audit_control,ignore_index=True).to_csv(out/'heldout_contrast_check.csv.gz',index=False)
