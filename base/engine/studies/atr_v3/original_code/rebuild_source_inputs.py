#!/usr/bin/env python3
"""Portable source-data reconstruction and comparison against prepared inputs.

This is a data audit, not a model-training or blinded-evaluation entry point.
Historical pair assignments and numerical extraction rules are preserved.
Outputs are written to a separate directory; bundled prepared inputs are read-only.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(4*1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def write_json(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_source(path,expected):
    path=Path(path).resolve()
    if not path.is_file():raise FileNotFoundError(path)
    if path.stat().st_size!=expected.get('bytes',expected.get('size')):
        raise ValueError(f'Unexpected source size: {path.name}')
    observed=sha(path)
    if observed!=expected['sha256']:raise ValueError(f'Source SHA-256 differs: {path.name}')
    return {'file_name':path.name,'size_bytes':path.stat().st_size,'sha256':observed}


def verify_prepared(data,meta,manifest):
    verified={}
    for name,entry in manifest['prepared_files'].items():
        p=data/name
        if not p.is_file() or sha(p)!=entry['sha256']:
            raise ValueError(f'Prepared input differs from its source manifest: {name}')
        verified[name]=entry
    for name,entry in manifest['source_metadata_files'].items():
        p=meta/name
        if not p.is_file() or sha(p)!=entry['sha256']:
            raise ValueError(f'Bundled source metadata changed: {name}')
    return {'prepared_files_verified':verified,'source_metadata_files_verified':len(manifest['source_metadata_files'])}


def csv_comparison(actual,expected):
    a=pd.read_csv(actual);b=pd.read_csv(expected)
    pd.testing.assert_frame_equal(a,b,check_dtype=False,check_exact=False,rtol=1e-12,atol=1e-12)
    return {'rows':len(a),'columns':list(a.columns),'values_match':True,'byte_identical':sha(actual)==sha(expected)}


def rebuild_all_targets(raw,out,prepared):
    features=pd.read_csv(out/'features.csv')
    features=features[features.eligible].copy()
    constructs=pd.read_csv(out/'eligible_constructs.csv').fillna('')
    constructs=constructs[constructs.kind.eq('double')]
    if not constructs.construct_id.is_unique:raise ValueError('Duplicate construct identifiers')
    wanted=constructs.set_index('construct_id')[['hgnc_a','hgnc_b']].to_dict('index')
    qc=json.loads((out/'qc_contract_v1.json').read_text())
    norm=json.loads((out/'normalization.json').read_text())['centers']
    values=defaultdict(list);seen=set()
    with gzip.open(raw,'rt') as handle:
        expected_header=['double','Rep1_T0','Rep1_UT','Rep1_DRUG','Rep2_T0','Rep2_UT','Rep2_DRUG']
        if handle.readline().strip().split('\t')!=expected_header:raise ValueError('Raw column schema differs')
        for line in handle:
            c=line.rstrip('\n').split('\t')
            if c[0] not in wanted:continue
            if c[0] in seen:raise ValueError('Duplicate raw construct')
            seen.add(c[0]);m=wanted[c[0]];key=tuple(sorted((m['hgnc_a'],m['hgnc_b'])))
            t0=[int(c[1]),int(c[4])];drug=[int(c[3]),int(c[6])]
            if min(t0)<qc['construct_t0_min_each_rep']:raise ValueError('Qualified construct violates T0 threshold')
            p=qc['pseudocount']
            values[key].append([math.log2((drug[r]+p)/(t0[r]+p))-norm[f'drug_lr{r+1}'] for r in [0,1]])
    if seen!=set(wanted):raise ValueError('Missing eligible constructs')
    rows=[]
    for r in features.itertuples(index=False):
        a=np.asarray(values[tuple(sorted((r.hgnc_a,r.hgnc_b)))])
        if len(a)!=r.n_constructs:raise ValueError('Pair construct count differs')
        y=a.mean(0)
        rows.append({'hgnc_a':r.hgnc_a,'hgnc_b':r.hgnc_b,'gene_a':r.gene_a,'gene_b':r.gene_b,'group':r.group,
                     'n_constructs':len(a),'rep1_target':y[0],'rep2_target':y[1]})
    result=pd.DataFrame(rows)
    result.to_csv(out/'all_targets_reconstructed.csv',index=False)
    reference=pd.read_csv(prepared/'all_targets_FOR_SCORING.csv')
    keys=['hgnc_a','hgnc_b','group','n_constructs']
    merged=result.merge(reference,on=keys,suffixes=('_new','_prepared'),validate='one_to_one')
    if len(merged)!=len(result) or len(merged)!=len(reference):raise ValueError('Target universe differs')
    diffs={}
    for rep in [1,2]:
        x=merged[f'rep{rep}_target_new'].to_numpy();y=merged[f'rep{rep}_target_prepared'].to_numpy()
        if not np.isfinite(x).all() or not np.allclose(x,y,rtol=1e-12,atol=1e-12):raise ValueError('Rebuilt target values differ')
        diffs[f'rep{rep}_max_abs_difference']=float(np.max(np.abs(x-y)))
    return {'pairs':len(result),'qualified_double_constructs':len(seen),'matches_prepared_targets':True,**diffs}


def functional_reconstruction(raw,out,root,manifest):
    source=check_source(raw,manifest['raw_sources']['functional'])
    out.mkdir(parents=True,exist_ok=True)
    meta=root/'data/source_metadata';plan=meta/'protocol'
    qc=json.loads((plan/'qc_contract_template.json').read_text())
    qc['raw_file']=str(raw.resolve());qc['protocol_file']=str((plan/'protocol_v1.json').resolve())
    qc['execution_note']='Resolved paths for source reconstruction; this does not create a new pre-analysis registration.'
    write_json(out/'qc_contract_v1.json',qc)
    (out/'qc_contract_v1.sha256').write_text(sha(out/'qc_contract_v1.json')+'  qc_contract_v1.json\n')
    mod=load_module('atr_portable_functional_extract',root/'code/source_extract/prepare_functional.py')
    mod.HERE=out;mod.ROOT=root;mod.PLAN=plan
    mod.main()
    comparisons={name:csv_comparison(out/name,root/'data'/name) for name in ['features.csv','development_targets.csv']}
    targets=rebuild_all_targets(raw,out,root/'data')
    return {'source':source,'prepared_comparisons':comparisons,'all_target_comparison':targets}


def rna_reconstruction(raw,out,root,manifest):
    source=check_source(raw,manifest['raw_sources']['rna'])
    out.mkdir(parents=True,exist_ok=True)
    mod=load_module('atr_portable_rna_extract',root/'code/source_extract/extract_rna_inputs.py')
    mod.HERE=out;mod.WORKSPACE=root;mod.META=root/'data/source_metadata/rna'
    mod.PLAN=root/'data/source_metadata/protocol';mod.SOURCE=raw.resolve()
    mod.main()
    arrays={}
    with np.load(out/'gene_expression.npz',allow_pickle=False) as a,np.load(root/'data/gene_expression.npz',allow_pickle=False) as b:
        if a.files!=b.files:raise ValueError('RNA array names/order changed')
        for key in a.files:
            x=a[key];y=b[key]
            if x.shape!=y.shape or x.dtype!=y.dtype:raise ValueError(f'RNA shape/type changed: {key}')
            if x.dtype.kind in 'fc':
                equal=np.array_equal(x,y,equal_nan=True)
                match=np.allclose(x,y,rtol=1e-7,atol=1e-7,equal_nan=True)
            else:equal=match=np.array_equal(x,y)
            if not match:raise ValueError(f'RNA values changed: {key}')
            arrays[key]={'shape':list(x.shape),'dtype':str(x.dtype),'array_identical':bool(equal),'within_tolerance':True}
    quality=csv_comparison(out/'gene_quality.csv',root/'data/gene_quality.csv')
    return {'source':source,'gene_expression_arrays':arrays,'gene_quality':quality}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['check','functional','rna','all'],default='check',help='check verifies bundled prepared inputs; raw reconstruction is optional')
    parser.add_argument('--raw-counts',type=Path,help='Herken GSE312636 GI experiment1 gzipped counts; defaults to the bundled data/raw file')
    parser.add_argument('--rna-h5ad',type=Path,help='Official Replogle K562_gwps_normalized_bulk_01.h5ad, downloaded separately')
    parser.add_argument('--out-dir',type=Path,help='Separate reconstruction output directory; default: source_rebuild below this package')
    args=parser.parse_args()
    root=ROOT.resolve();meta=root/'data/source_metadata'
    manifest=json.loads((meta/'source_manifest.json').read_text())
    result={'stage':args.stage,'historical_targets_previously_examined':True,'prepared_verification':verify_prepared(root/'data',meta,manifest)}
    out=(args.out_dir or root/'source_rebuild').resolve()
    if out==root or out==root/'data' or root/'data' in out.parents:
        raise ValueError('Use an output directory outside the bundled data directory')
    if args.stage in ['functional','all']:
        raw=(args.raw_counts or root/'data/raw/Herken_GI1_counts.txt.gz').resolve()
        result['functional']=functional_reconstruction(raw,out/'functional',root,manifest)
    if args.stage in ['rna','all']:
        if args.rna_h5ad is None:parser.error('--rna-h5ad is required for RNA reconstruction; it is not needed to train models from prepared inputs')
        result['rna']=rna_reconstruction(args.rna_h5ad,out/'rna',root,manifest)
    result['passed']=True
    out.mkdir(parents=True,exist_ok=True)
    write_json(out/'verification.json',result)
    print(json.dumps({'passed':True,'stage':args.stage,'report':str(out/'verification.json')},ensure_ascii=False))


if __name__=='__main__':main()
