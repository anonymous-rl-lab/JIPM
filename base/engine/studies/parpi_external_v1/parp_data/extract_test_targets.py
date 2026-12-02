#!/usr/bin/env python3
"""Decode held-out PARPi targets only after complete prediction-seal validation.

The seal must be named predictions_frozen.json, bind the immutable experiment
protocol, hash every listed file, and declare all model names in each of the
four batch/direction jobs. The gate verifies every model's complete held-out row
coverage and finite predictions before this script opens raw NIRAP endpoints.
"""
from pathlib import Path
from collections import defaultdict
import argparse, csv, gzip, hashlib, json, math, time
import numpy as np
import pandas as pd

TEST_GROUPS={'primary_pair_test','strict_gene_test','bridge_secondary_only'}
SCHEMA={'row_id','pair_id','hgnc_a','hgnc_b','group','model','prediction','input_rep','target_rep','batch'}
EXPECTED_JOBS={f'{batch}_D{rep}_Y{3-rep}' for batch in ['2023','2022'] for rep in [1,2]}
REQUIRED_EXTERNAL={'EMF_b_raw_endpoint','EMF_b_natural_transport_residual',
                   'KEMF_b_raw_endpoint','KEMF_b_natural_transport_residual',
                   'NGMC_raw_endpoint','NGMC_natural_transport_residual','best_external'}
REQUIRED_KERNEL={'PaD','strong_additive','ordinary_joint','PaD_ATR_locked','D_HGB','natural','calibrated_natural'}
REQUIRED_MODELS=REQUIRED_EXTERNAL|REQUIRED_KERNEL
HEADER=['FirstPosition','SecondPosition','T0.R1','T0.R2','DMSO.R1','DMSO.R2','NIRAP.R1','NIRAP.R2']


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda:handle.read(4*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def write_json(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def check_access(data):
    audit=json.loads((data/'access_audit.json').read_text())
    if audit['heldout_drug_double_numeric_fields_parsed']!=0 or audit['heldout_target_file_created']:
        raise ValueError('Training-preparation audit does not establish withheld test targets')
    for name,expected in audit['output_sha256'].items():
        if sha(data/name)!=expected:raise ValueError('Prepared data changed after training preparation: '+str(data/name))
    return audit


def validate_seal(root,seal_path):
    if seal_path.name!='predictions_frozen.json':raise ValueError('Expected predictions_frozen.json')
    seal=json.loads(seal_path.read_text())
    if seal.get('status')!='frozen':raise ValueError('Prediction seal status must be frozen')
    protocol=root/'protocol/experiment_protocol.json'
    protocol_sha=sha(protocol)
    if seal.get('protocol_sha256')!=protocol_sha:raise ValueError('Prediction seal protocol mismatch')
    original_sha=(root/'protocol/experiment_protocol.sha256').read_text().split()[0]
    if original_sha!=protocol_sha:raise ValueError('Protocol differs from original freeze')
    specification=json.loads(protocol.read_text())
    for name,expected in specification['inputs_sha256'].items():
        if sha(root/name)!=expected:raise ValueError('Protocol-bound source changed: '+name)
    declared=seal.get('models_by_job',{})
    if set(declared)!=EXPECTED_JOBS:raise ValueError('Seal must declare both directions in both batches')
    for job,names in declared.items():
        if not isinstance(names,list) or len(names)!=len(set(names)) or not names:
            raise ValueError('Models must be a nonempty unique list: '+job)
        if set(names)!=REQUIRED_MODELS:raise ValueError('Seal must declare all 14 predetermined models: '+job)
    files=seal.get('files',{})
    if not isinstance(files,dict) or not files:raise ValueError('No frozen files listed')
    predictions=[];hashes={}
    for name,entry in files.items():
        path=(root/name).resolve()
        if not path.is_relative_to(root):raise ValueError('Frozen path escapes experiment directory')
        expected=entry if isinstance(entry,str) else entry['sha256']
        if not path.is_file() or sha(path)!=expected:raise ValueError('Frozen artifact missing/changed: '+name)
        hashes[name]=expected
        if path.suffix.lower()!='.csv':continue
        columns=set(pd.read_csv(path,nrows=0).columns)
        if {'row_id','model','prediction'}<=columns:
            if not SCHEMA<=columns:raise ValueError('Prediction CSV has incomplete schema: '+name)
            if {'target','outcome','rep1_target','rep2_target','squared_loss','absolute_loss'}&columns:
                raise ValueError('Prediction CSV contains target-dependent columns: '+name)
            frame=pd.read_csv(path,dtype={'batch':str})
            frame['_frozen_file']=name;predictions.append(frame)
    if not predictions:raise ValueError('No prediction CSVs found in seal')
    all_predictions=pd.concat(predictions,ignore_index=True)
    if not np.isfinite(all_predictions.prediction.to_numpy(dtype=float)).all():raise ValueError('Nonfinite frozen prediction')
    if not set(all_predictions.batch)<= {'2023','2022'}:raise ValueError('Unexpected prediction batch')
    if not (all_predictions.input_rep+all_predictions.target_rep).eq(3).all():raise ValueError('Prediction repeat direction invalid')
    if not all_predictions.input_rep.isin([1,2]).all():raise ValueError('Invalid input repeat')
    if all_predictions.duplicated(['batch','input_rep','target_rep','model','row_id']).any():raise ValueError('Repeated frozen prediction key')
    coverage={};access={}
    for batch in ['2023','2022']:
        data=root/'parp_data'/batch/'data';access[batch]=check_access(data)
        if access[batch]['protocol_sha256']!=protocol_sha:raise ValueError('Prepared data protocol mismatch')
        features=pd.read_csv(data/'eligible_features.csv');held=features[features.group.isin(TEST_GROUPS)].set_index('row_id')
        for rep in [1,2]:
            name=f'{batch}_D{rep}_Y{3-rep}'
            frame=all_predictions[all_predictions.batch.eq(batch)&all_predictions.input_rep.eq(rep)&all_predictions.target_rep.eq(3-rep)]
            if set(frame.model)!=set(declared[name]):raise ValueError('Predicted model set differs from seal: '+name)
            for model,part in frame.groupby('model'):
                if not part.row_id.is_unique or set(part.row_id)!=set(held.index):raise ValueError('Incomplete held-out model coverage: '+name+'/'+model)
                aligned=held.loc[part.row_id]
                for column in ['pair_id','hgnc_a','hgnc_b','group']:
                    if not np.array_equal(part[column].to_numpy(),aligned[column].to_numpy()):raise ValueError('Prediction identity mismatch: '+name+'/'+model+'/'+column)
            coverage[name]={'models':declared[name],'pairs_per_model':len(held),'total_predictions':len(frame),
                            'groups':held.group.value_counts().to_dict()}
    return {'status':'PASS','prediction_seal_sha256':sha(seal_path),'protocol_sha256':protocol_sha,
            'frozen_artifact_sha256':hashes,'jobs':coverage,'heldout_target_values_read_by_gate':0},access


def extract(root,batch,out,gate,audit):
    data=root/'parp_data'/batch/'data'
    raw=root/'raw'/f'GSE284018_read_counts{batch}.txt.gz'
    if sha(raw)!=audit['source_sha256']:raise ValueError('Raw source changed after preparation')
    features=pd.read_csv(data/'eligible_features.csv')
    held=features[features.group.isin(TEST_GROUPS)].copy()
    row_meta=held.set_index('row_id')
    ledger=pd.read_csv(data/'eligible_double_constructs.csv')
    ledger=ledger[ledger.group.isin(TEST_GROUPS)]
    if set(ledger.row_id)!=set(held.row_id):raise ValueError('Held-out construct ledger differs from feature set')
    keys=list(zip(ledger.guide_a,ledger.guide_b));wanted=dict(zip(keys,ledger.row_id.astype(int)))
    if len(wanted)!=len(ledger):raise ValueError('Duplicate guide construct')
    normalization=json.loads((data/'normalization.json').read_text())
    if normalization['pseudocount']!=10.0:raise ValueError('Unexpected pseudocount')
    center=normalization['centers'];values=defaultdict(list);seen=set();numeric=0
    with gzip.open(raw,'rt',newline='') as stream:
        reader=csv.reader(stream,delimiter='\t')
        if next(reader)!=HEADER:raise ValueError('Raw schema changed')
        for fields in reader:
            key=(fields[0],fields[1]);row=wanted.get(key)
            if row is None:continue
            if key in seen:raise ValueError('Repeated raw construct')
            seen.add(key)
            t01,t02=int(fields[2]),int(fields[3])
            if min(t01,t02)<50:raise ValueError('Construct eligibility changed')
            n1,n2=int(fields[6]),int(fields[7]);numeric+=2
            values[row].append([math.log2((n1+10.0)/(t01+10.0))-center['drug_lr1'],
                                math.log2((n2+10.0)/(t02+10.0))-center['drug_lr2']])
    if len(seen)!=len(wanted):raise ValueError('Missing raw held-out construct')
    records=[]
    for f in held.sort_values('row_id').to_dict('records'):
        pair_values=np.asarray(values[int(f['row_id'])],dtype=float)
        if len(pair_values)!=f['n_constructs']:raise ValueError('Pair aggregation denominator changed')
        y=pair_values.mean(axis=0)
        records.append({**{k:f[k] for k in ['row_id','pair_id','hgnc_a','hgnc_b','gene_a','gene_b','group','n_constructs']},
                        'rep1_target':float(y[0]),'rep2_target':float(y[1])})
    test=pd.DataFrame(records)
    development=pd.read_csv(data/'development_targets.csv',float_precision='round_trip')
    complete=pd.concat([development,test],ignore_index=True).sort_values('row_id')
    if not complete.row_id.is_unique or set(complete.row_id)!=set(features.row_id):raise ValueError('Complete target universe mismatch')
    assert np.isfinite(complete[['rep1_target','rep2_target']].to_numpy()).all()
    test.to_csv(out/'test_targets.csv',index=False);complete.to_csv(out/'all_targets_FOR_SCORING.csv',index=False)
    return {'batch':batch,'heldout_pairs':len(test),'all_pairs':len(complete),'heldout_constructs':len(seen),
            'heldout_NIRAP_numeric_values_parsed_after_prediction_gate':numeric,'test_groups':test.group.value_counts().to_dict(),
            'source_sha256':audit['source_sha256'],'prediction_seal_sha256':gate['prediction_seal_sha256'],
            'targets_sha256':{'test_targets.csv':sha(out/'test_targets.csv'),'all_targets_FOR_SCORING.csv':sha(out/'all_targets_FOR_SCORING.csv')}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--prediction-seal',type=Path)
    p.add_argument('--batch',choices=['2023','2022']);p.add_argument('--output',type=Path)
    p.add_argument('--gate-only',action='store_true');args=p.parse_args();start=time.monotonic()
    root=args.root.resolve();seal=(args.prediction_seal or root/'predictions_frozen.json').resolve()
    gate,access=validate_seal(root,seal)
    if args.gate_only:
        print(json.dumps(gate,indent=2));return
    if args.batch is None or args.output is None:p.error('--batch and --output are required to decode test targets')
    out=args.output.resolve()
    if out.exists() and any(out.iterdir()):raise ValueError('Use a new target-output directory')
    out.mkdir(parents=True,exist_ok=True);write_json(out/'prediction_gate.json',gate)
    # All four jobs and every frozen output have been verified before this call.
    result=extract(root,args.batch,out,gate,access[args.batch])
    result.update(status='PASS',elapsed_seconds=time.monotonic()-start,code_sha256=sha(__file__))
    write_json(out/'unblinding_audit.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()
