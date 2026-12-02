#!/usr/bin/env python3
"""Prepare lawful PARPi inputs and train/development targets after protocol seal.

Only NTC, selected-gene single perturbation, and train/development double-drug
columns are converted numerically. Held-out double-drug columns are deliberately
never parsed. All cohort eligibility is inherited from the separate T0-only
audit, and all groups/row identities are inherited from the sealed split.
"""
from pathlib import Path
from collections import Counter, defaultdict
import argparse, csv, gzip, hashlib, json, math, os, shutil, time
import numpy as np
import pandas as pd

ALLOWED_GROUPS={'train','development'}
HELDOUT_GROUPS={'primary_pair_test','strict_gene_test','bridge_secondary_only'}
HEADER=['FirstPosition','SecondPosition','T0.R1','T0.R2','DMSO.R1','DMSO.R2','NIRAP.R1','NIRAP.R2']


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda:handle.read(4*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def write_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


def main():
    started=time.monotonic()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol',type=Path,required=True)
    parser.add_argument('--protocol-sha256',required=True)
    parser.add_argument('--pair-split',type=Path,required=True)
    parser.add_argument('--raw',type=Path,required=True)
    parser.add_argument('--qc-dir',type=Path,required=True)
    parser.add_argument('--rna-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if sha(args.protocol)!=args.protocol_sha256:raise ValueError('Sealed protocol hash changed')
    # Read protocol metadata for audit identity. Numerical extraction constants
    # below retain the pre-target source QC and original ATR scale definition.
    protocol=json.loads(args.protocol.read_text())
    root=args.protocol.resolve().parents[1]
    for name,expected in protocol['inputs_sha256'].items():
        if sha(root/name)!=expected:raise ValueError('Sealed protocol input changed: '+name)
    if sha(args.pair_split)!=protocol['inputs_sha256']['protocol/initial_pair_split.csv']:
        raise ValueError('Pair split differs from protocol seal')
    out=args.output.resolve()
    if out.exists() and any(out.iterdir()):raise ValueError('Use a fresh output directory')
    out.mkdir(parents=True,exist_ok=True)
    audit=json.loads((args.qc_dir/'t0_qc_audit.json').read_text())
    if audit['source_sha256']!=sha(args.raw):raise ValueError('Raw screen source changed after T0 audit')
    for name,expected in audit['output_sha256'].items():
        if sha(args.qc_dir/name)!=expected:raise ValueError('T0 audit output changed: '+name)
    assert audit['endpoint_numeric_fields_parsed']==0
    split=pd.read_csv(args.pair_split).fillna('')
    required={'row_id','pair_id','hgnc_a','hgnc_b','group'}
    if not required<=set(split):raise ValueError('Frozen pair split lacks required identity fields')
    assert split.row_id.is_unique and split.pair_id.is_unique
    assert set(split.group)<=ALLOWED_GROUPS|HELDOUT_GROUPS
    pairs=pd.read_csv(args.qc_dir/'pair_qc_primary_RNA.csv').fillna('')
    selected=split.merge(pairs,on=['hgnc_a','hgnc_b'],how='left',validate='one_to_one')
    if len(selected)!=len(split) or selected.eligible.isna().any():raise ValueError('Split universe differs from input-QC universe')
    eligible=selected[selected.eligible].copy()
    pair_map={tuple(sorted((r['hgnc_a'],r['hgnc_b']))):r for r in eligible.to_dict('records')}
    mapping=pd.read_csv(args.rna_dir/'gene_mapping_coverage.csv').fillna('')
    lookup=mapping[mapping.hgnc_id.ne('')].set_index('screen_symbol').hgnc_id.to_dict()
    gene_qc=pd.read_csv(args.qc_dir/'gene_qc.csv').fillna('')
    allowed_genes=set(gene_qc.loc[gene_qc.primary_RNA_and_single_T0_QC,'hgnc_id'])
    t0=np.load(args.qc_dir/'t0_counts.npz',allow_pickle=False)
    guides=t0['guide_ids'];gi={g:i for i,g in enumerate(guides)}
    t01,t02=t0['t0_rep1'],t0['t0_rep2'];valid=(t01>=50)&(t02>=50)
    symbol={g:g.split('_')[0] for g in guides}
    group_drug=Counter();access=Counter();controls=[];single_rows=defaultdict(list);double_rows=defaultdict(list)
    pseudo=10.0
    with gzip.open(args.raw,'rt',newline='') as stream:
        reader=csv.reader(stream,delimiter='\t')
        if next(reader)!=HEADER:raise ValueError('Raw column schema changed')
        for values in reader:
            ga,gb=values[:2];i,j=gi[ga],gi[gb]
            if not valid[i,j]:continue
            sa,sb=symbol[ga],symbol[gb]
            kind=None;key=None;guide=None
            if sa==sb=='non-targeting':kind='control'
            elif sa=='non-targeting' and lookup.get(sb) in allowed_genes:
                kind='single';key=lookup[sb];guide=gb
            elif sb=='non-targeting' and lookup.get(sa) in allowed_genes:
                kind='single';key=lookup[sa];guide=ga
            elif sa!=sb and sa in lookup and sb in lookup:
                key=tuple(sorted((lookup[sa],lookup[sb])))
                if key in pair_map:kind='double'
            if kind is None:continue
            t0s=(int(values[2]),int(values[3]));access['T0_values']+=2
            if t0s!=(int(t01[i,j]),int(t02[i,j])):raise ValueError('Source T0 differs from sealed audit')
            record={'guide_a':ga,'guide_b':gb,'t01':t0s[0],'t02':t0s[1]}
            for rep in (1,2):
                value=int(values[3+rep]);access['DMSO_values']+=1
                record[f'ut_lr{rep}']=math.log2((value+pseudo)/(t0s[rep-1]+pseudo))
            allowed=kind!='double' or pair_map[key]['group'] in ALLOWED_GROUPS
            if allowed:
                for rep in (1,2):
                    value=int(values[5+rep]);access[f'NIRAP_{kind}_values']+=1
                    record[f'drug_lr{rep}']=math.log2((value+pseudo)/(t0s[rep-1]+pseudo))
                if kind=='double':group_drug[pair_map[key]['group']]+=2
            elif kind=='double':
                assert pair_map[key]['group'] in HELDOUT_GROUPS
                assert 'drug_lr1' not in record and 'drug_lr2' not in record
            if kind=='control':controls.append(record)
            elif kind=='single':record['target_guide']=guide;single_rows[key].append(record)
            else:double_rows[key].append(record)
    assert len(controls)==audit['NTC_constructs_T0_qualified']
    norm={f'{end}_lr{rep}':float(np.median([r[f'{end}_lr{rep}'] for r in controls]))
          for rep in (1,2) for end in ('ut','drug')}
    singles={}
    for gid,records in single_rows.items():
        target_guides=sorted(set(r['target_guide'] for r in records));assert len(target_guides)==2
        singles[gid]={field:float(np.mean([np.mean([r[field]-center for r in records if r['target_guide']==g])
                                         for g in target_guides])) for field,center in norm.items()}
    features=[];targets=[];construct_ledger=[]
    for key,pair in sorted(pair_map.items(),key=lambda item:int(item[1]['row_id'])):
        records=double_rows[key];assert len(records)==pair['n_constructs']
        f={k:pair[k] for k in ['row_id','pair_id','hgnc_a','hgnc_b','gene_a','gene_b','group']}
        f.update(eligible=True,n_constructs=len(records),n_designed_constructs=8,
                 n_orientation_ab=pair['n_orientation_ab'],n_orientation_ba=pair['n_orientation_ba'],reason='',
                 t0_rep1_min=min(r['t01'] for r in records),t0_rep2_min=min(r['t02'] for r in records))
        for rep in (1,2):
            for end in ('ut','drug'):
                for suffix,gid in [('a',pair['hgnc_a']),('b',pair['hgnc_b'])]:
                    f[f'rep{rep}_{end}_{suffix}']=singles[gid][f'{end}_lr{rep}']
            f[f'rep{rep}_ut_ab']=float(np.mean([r[f'ut_lr{rep}']-norm[f'ut_lr{rep}'] for r in records]))
        features.append(f)
        if pair['group'] in ALLOWED_GROUPS:
            targets.append({**{k:f[k] for k in ['row_id','pair_id','hgnc_a','hgnc_b','gene_a','gene_b','group','n_constructs']},
                            'rep1_target':float(np.mean([r['drug_lr1']-norm['drug_lr1'] for r in records])),
                            'rep2_target':float(np.mean([r['drug_lr2']-norm['drug_lr2'] for r in records]))})
        else:assert all('drug_lr1' not in r and 'drug_lr2' not in r for r in records)
        for record in records:
            construct_ledger.append({'row_id':f['row_id'],'hgnc_a':f['hgnc_a'],'hgnc_b':f['hgnc_b'],'group':f['group'],
                                     'guide_a':record['guide_a'],'guide_b':record['guide_b']})
    frame=pd.DataFrame(features);target_frame=pd.DataFrame(targets)
    assert len(frame)==audit['primary_RNA_pairs_after_T0_QC']
    assert np.isfinite(frame[[c for c in frame if c.startswith('rep')]].to_numpy(dtype=float)).all()
    assert set(target_frame.row_id)==set(frame.loc[frame.group.isin(ALLOWED_GROUPS),'row_id'])
    frame.to_csv(out/'eligible_features.csv',index=False)
    target_frame.to_csv(out/'development_targets.csv',index=False)
    pd.DataFrame(construct_ledger).to_csv(out/'eligible_double_constructs.csv',index=False)
    selected.to_csv(out/'full_split_with_QC.csv',index=False)
    for name in ['gene_expression.npz','gene_quality.csv','gene_mapping_coverage.csv']:
        try:os.link(args.rna_dir/name,out/name)
        except OSError:shutil.copyfile(args.rna_dir/name,out/name)
    write_json(out/'normalization.json',{'centers':norm,'pseudocount':pseudo,
        'scale':'NTC-centered log2((endpoint+10)/(T0+10)); no population-doubling division',
        'eligible_control_constructs':len(controls),'same_T0_qualified_constructs_all_repeats_and_endpoints':True})
    report={'status':'PASS','protocol_file':args.protocol.name,'protocol_sha256':args.protocol_sha256,
            'pair_split_sha256':sha(args.pair_split),'source_file':args.raw.name,'source_sha256':sha(args.raw),
            'T0_audit_sha256':sha(args.qc_dir/'t0_qc_audit.json'),'code_sha256':sha(__file__),
            'input_pair_count':len(frame),'input_gene_count':len(set(frame.hgnc_a)|set(frame.hgnc_b)),
            'group_counts':frame.group.value_counts().to_dict(),'permitted_training_target_rows':len(target_frame),
            'numeric_fields_parsed':dict(access),'drug_double_numeric_fields_by_group':dict(group_drug),
            'heldout_drug_double_numeric_fields_parsed':0,'heldout_target_file_created':False,
            'target_supervision':'Both training-replicate labels are supplied only for frozen train/development pairs; each direction must choose target=3-input_rep, matching v3.',
            'cohort':'Input-only RNA>=100 and original ATR T0/guide QC; original split retained without replacement.',
            'RNA_PCA_or_model_fitted':False,'author_endpoint_or_median35_guide_filter_applied':False,
            'elapsed_seconds':time.monotonic()-started}
    report['output_sha256']={p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file()}
    write_json(out/'access_audit.json',report)
    print(json.dumps({k:report[k] for k in ['status','input_pair_count','input_gene_count','group_counts','permitted_training_target_rows','heldout_drug_double_numeric_fields_parsed']},indent=2))


if __name__=='__main__':main()
