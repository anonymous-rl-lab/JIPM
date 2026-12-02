"""Fit warm low-rank strength on frozen training-pool out-of-fold predictions; cold pairs use the refitted no-L candidate."""
from hashlib import sha256
import io
import json
from pathlib import Path
import tarfile

import numpy as np
import pandas as pd

ID=['row_id','pair_id','hgnc_a','hgnc_b','group']
GROUPS=['primary_pair_test','bridge_secondary_only','strict_gene_test']
ALL_TASKS=[(batch,rep) for batch in [2023,2022] for rep in [1,2]]
SR='PaD_shared'
NOL='matched_no_L'
def read(path,**kwargs):
    return pd.read_csv(path,float_precision='round_trip',**kwargs)

def digest(path):
    h=sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1<<20),b''):h.update(block)
    return h.hexdigest()

def get_models(path):
    d=read(path,usecols=[*ID,'model','prediction'])
    d=d[d.model.isin([SR,NOL])]
    wide=d.pivot(index=ID,columns='model',values='prediction').reset_index()
    assert set(wide.columns)==set(ID+[SR,NOL]) and np.isfinite(wide[[SR,NOL]]).all().all()
    assert wide.row_id.is_unique and wide.pair_id.is_unique
    return wide

def assert_same_ids(left,right):
    a=left.set_index('row_id').sort_index()
    b=right.set_index('row_id').loc[a.index]
    assert a.index.is_unique and b.index.is_unique
    assert a[ID[1:]].equals(b[ID[1:]])

def fit_coefficients(study,legacy,upstream):
    ref=upstream/'references/PARPi_v2'
    spec=json.loads((ref/'protocol/algorithm_freeze.json').read_text())
    tarpath=upstream/'engine/studies/parpi_optimization_v2/runtime_records.tar.xz'
    resplits=read(ref/'repeated_splits/comparisons_by_split_direction.csv').set_index(['year','input_rep','split_seed'])
    coeff=[];pred_bank=[];dev_scores=[]
    with tarfile.open(tarpath,'r:xz') as t:
        splits={m.name:t.extractfile(m).read() for m in t if m.isfile() and m.name.startswith('protocol/repeated_splits/')}
    for batch,rep in ALL_TASKS:
        task=f'{batch}_D{rep}_Y{3-rep}'
        targets=read(legacy/f'parp_data/{batch}/data/development_targets.csv')
        assert targets.row_id.is_unique and targets.pair_id.is_unique
        assert set(targets.group)<= {'train','development'}
        fresh=get_models(study/f'results/frozen_full/{task}/predictions_mean.csv')
        assert set(fresh.group)==set(GROUPS)
        assert set(fresh.pair_id).isdisjoint(targets.pair_id) and set(fresh.row_id).isdisjoint(targets.row_id)
        genes=set(targets.hgnc_a)|set(targets.hgnc_b)
        n_seen=fresh.hgnc_a.isin(genes).astype(int)+fresh.hgnc_b.isin(genes).astype(int)
        assert np.array_equal(n_seen.to_numpy(),fresh.group.map(dict(zip(GROUPS,[2,1,0]))).to_numpy())
        oof=[]
        for seed in spec['repeated_split_seeds']:
            splitfile=f'protocol/repeated_splits/{batch}_split_{seed}.csv'
            data=splits[splitfile]
            assert sha256(data).hexdigest()==spec['approved_split_sha256'][str(batch)][str(seed)]
            split=pd.read_csv(io.BytesIO(data))
            assert split.row_id.is_unique and set(split.row_id)==set(targets.row_id)
            eval_ids=set(split.loc[split.role.eq('evaluation'),'row_id'])
            directory=study/f'results/frozen_resplit/{task}_split_{seed}'
            pred=get_models(directory/'predictions_mean.csv')
            assert set(pred.row_id)==eval_ids
            assert_same_ids(pred,targets)
            df=pred.merge(targets[['row_id',f'rep{3-rep}_target']].rename(columns={f'rep{3-rep}_target':'y'}),on='row_id',validate='1:1')
            m=np.square(df[[SR,NOL]].to_numpy()-df.y.to_numpy()[:,None]).mean(0)
            published=resplits.loc[(batch,rep,seed),[SR,NOL]].to_numpy()
            assert np.allclose(m,published,atol=5.e-15,rtol=0)
            dev_scores.append(dict(batch=batch,input_rep=rep,split_seed=seed,n=len(df),old_mse=m[0],no_L_mse=m[1],published_max_error=float(abs(m-published).max())))
            d=df[SR]-df[NOL];res=df.y-df[NOL]
            oof.append(pd.DataFrame({'pair_id':df.pair_id,'num':res*d,'den':d*d}))
        oof=pd.concat(oof,ignore_index=True)
        # Repeat occurrences do not gain extra weight. We average squared-loss
        # contributions within a pair, then minimize their equally weighted sum.
        pairmom=oof.groupby('pair_id',sort=True)[['num','den']].mean()
        raw=float(pairmom.num.sum()/pairmom.den.sum()) if pairmom.den.sum()>0 else 1.
        gamma=float(np.clip(raw,0,1))
        coeff.append(dict(batch=batch,direction=f'D{rep}_Y{3-rep}',gamma=gamma,unconstrained=raw,dev_unique_pairs=len(pairmom),oof_pair_occurrences=len(oof),training_pool_pairs=len(targets),outer_overlap=0))
        # Preserve the exact reference endpoint at boundaries of the shrinkage family.
        warm = fresh[SR] if gamma==1 else fresh[NOL] if gamma==0 else fresh[NOL]+gamma*(fresh[SR]-fresh[NOL])
        fresh=fresh.rename(columns={SR:'legacy_prediction',NOL:'no_L_prediction'})
        fresh['treated_prediction']=np.where(n_seen.eq(2),warm,fresh.no_L_prediction)
        fresh['batch']=batch;fresh['direction']=f'D{rep}_Y{3-rep}'
        pred_bank.append(fresh)
    return coeff,pd.concat(pred_bank,ignore_index=True),pd.DataFrame(dev_scores)

def predict(evidence,output):
    upstream=evidence['v42_source']; engine=evidence['restored_predictions']/'studies'
    coeff,table,checks=fit_coefficients(engine/'parpi_optimization_v2',engine/'parpi_external_v1',upstream)
    output.parent.mkdir(parents=True,exist_ok=True)
    table.to_csv(output,index=False,compression={'method':'gzip','mtime':0} if output.name.endswith('.gz') else None)
    pd.DataFrame(coeff).to_csv(output.parent/'coefficients.csv',index=False)
    checks.to_csv(output.parent/'resplit_replay.csv',index=False)
    seal={'method':'bounded least squares per batch and replicate direction, using five v42 training-pool OOF splits, each pair given one total unit of weight','route':'primary_pair_test=bounded blend, 1 or 0 represented genes receive matched_no_L','inputs':'released three-seed mean predictions plus original training-pool labeled data; formal evaluation labels not read by predictor','prediction_sha256':digest(output),'coefficients_sha256':digest(output.parent/'coefficients.csv'),'n':len(table),'scientific_base_model_refit':False}
    (output.parent/'prediction_seal.json').write_text(json.dumps(seal,indent=2)+'\n')

if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("restored", type=Path)
    parser.add_argument("output", type=Path)
    args=parser.parse_args()
    predict({"v42_source":args.base, "restored_predictions":args.restored}, args.output)
