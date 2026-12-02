#!/usr/bin/env python3
"""Extract full-screen PARPi RNA inputs without opening screen counts or targets.

The weighted aggregation, core-control mean, original column order, float32
storage and missingness propagation match the preserved ATR extractor. This
generalizes its cohort mapping to the complete PARPi guide library. No PCA,
global imputation, endpoint filtering or fitted representation occurs here.
"""
from pathlib import Path
from collections import defaultdict, Counter
import argparse, gzip, hashlib, json, sys
import h5py
import numpy as np
import pandas as pd

SOURCE_SHA256 = '37e48c474d8b5dead4151f96ea8f5fe7bbe6beb10eeea48685b740c3f74490a2'
SOURCE_BYTES = 374587922
OFFICIAL_MD5 = 'a3dfaa94ea8724217f5ecb1e14a5f0c8'


def sha(path, algorithm='sha256'):
    value=hashlib.new(algorithm)
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda:handle.read(4*1024*1024),b''):value.update(chunk)
    return value.hexdigest()


def strings(values):
    return np.asarray([v.decode() if isinstance(v,bytes) else str(v) for v in values],dtype=str)


def write_json(path, value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def symbol_resolver(hgnc):
    exact={s:g for s,g in zip(hgnc.symbol,hgnc.hgnc_id)}
    previous=defaultdict(set)
    for symbols,gid in zip(hgnc.prev_symbol,hgnc.hgnc_id):
        for symbol in symbols.split('|'):
            if symbol:previous[symbol].add(gid)
    def resolve(symbol):
        if symbol in exact:return exact[symbol],'approved_symbol'
        if len(previous[symbol])==1:return next(iter(previous[symbol])),'unique_previous_symbol'
        return '', 'ambiguous_previous_symbol' if len(previous[symbol])>1 else 'unmapped'
    return resolve


def weighted_available(values, weights):
    values=np.asarray(values,dtype=np.float64)
    good=np.isfinite(values)&np.isfinite(weights)&(weights>0)
    return float(np.average(values[good],weights=weights[good])) if good.any() else np.nan


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--raw-dir',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--atr-reference',type=Path,required=True)
    args=ap.parse_args();raw=args.raw_dir.resolve();out=args.output.resolve()
    if out.exists() and any(out.iterdir()):raise ValueError('Use an empty output directory')
    out.mkdir(parents=True,exist_ok=True)
    source=raw/'K562_gwps_normalized_bulk_01.h5ad'
    assert source.stat().st_size==SOURCE_BYTES and sha(source)==SOURCE_SHA256
    assert sha(source,'md5')==OFFICIAL_MD5
    fasta=raw/'GSE284018_sgRNA_reference_library.fasta.gz'
    with gzip.open(fasta,'rt') as handle:
        guides=[line[1:].strip() for line in handle if line.startswith('>')]
    assert len(guides)==len(set(guides))==1141
    guide_symbols=Counter(g.split('_')[0] for g in guides)
    assert guide_symbols.pop('non-targeting')==55
    assert len(guide_symbols)==543 and set(guide_symbols.values())=={2}
    hgnc=pd.read_csv(raw/'hgnc_complete_set.txt',sep='\t',dtype=str).fillna('')
    assert hgnc.hgnc_id.is_unique and hgnc.symbol.is_unique
    resolve=symbol_resolver(hgnc);byid=hgnc.set_index('hgnc_id')
    mapping=[]
    for symbol in sorted(guide_symbols):
        gid,kind=resolve(symbol)
        mapping.append({'screen_symbol':symbol,'hgnc_id':gid,'mapping_type':kind,
                        'approved_symbol':byid.loc[gid,'symbol'] if gid else '',
                        'target_ensembl_id':byid.loc[gid,'ensembl_gene_id'] if gid else ''})
    mapped=[x for x in mapping if x['hgnc_id']]
    assert len({x['hgnc_id'] for x in mapped})==len(mapped)
    with h5py.File(source,'r') as handle:
        assert handle['X'].shape==(11258,8248)
        obs={}
        for key,item in handle['obs'].items():
            values=item[:];obs[key]=strings(values) if values.dtype.kind in {'O','S','U'} else values
        obs=pd.DataFrame(obs)
        obs['parsed_gene_symbol']=[v.split('_')[1] if '_non-targeting_non-targeting_non-targeting' not in v else ''
                                   for v in obs.gene_transcript]
        obs['resolved_hgnc_id']=[resolve(s)[0] if s else '' for s in obs.parsed_gene_symbol]
        old_obs=pd.read_csv(args.atr_reference/'data/source_metadata/rna/replogle_K562_gwps_obs_metadata_with_genes.csv').fillna('')
        assert np.array_equal(obs.gene_transcript.to_numpy(),old_obs.gene_transcript.to_numpy())
        assert np.array_equal(obs.parsed_gene_symbol.to_numpy(),old_obs.gene_symbol.to_numpy())
        cells=obs.num_cells_filtered.to_numpy(dtype=np.float64)
        transcript_ids=strings(handle['var/gene_id'][:])
        codes=handle['var/gene_name'][:]
        categories=strings(handle['var/__categories/gene_name'][:])
        assert codes.min()>=0 and codes.max()<len(categories)
        transcript_symbols=categories[codes]
        assert len(np.unique(transcript_ids))==8248
        for record in mapping:
            indices=np.flatnonzero(obs.resolved_hgnc_id.eq(record['hgnc_id']).to_numpy()) if record['hgnc_id'] else np.array([],int)
            record.update(in_replogle=bool(len(indices)),rna_constructs=len(indices),
                          rna_filtered_cells=float(cells[indices].sum()),
                          replogle_symbols='|'.join(sorted(set(obs.iloc[indices].parsed_gene_symbol))),
                          primary_RNA_ge100=bool(len(indices) and cells[indices].sum()>=100),
                          sensitivity_RNA_ge50=bool(len(indices) and cells[indices].sum()>=50))
        available=sorted((v for v in mapping if v['in_replogle']),key=lambda x:int(x['hgnc_id'].split(':')[1]))
        group_indices=[np.flatnonzero(obs.resolved_hgnc_id.eq(v['hgnc_id']).to_numpy()) for v in available]
        target_indices=np.sort(np.concatenate(group_indices))
        assert len(target_indices)==len(np.unique(target_indices))
        assert np.isfinite(cells[target_indices]).all() and (cells[target_indices]>0).all()
        is_ntc=obs.gene_transcript.str.contains('_non-targeting_non-targeting_non-targeting',regex=False).to_numpy()
        core=obs.core_control.to_numpy(dtype=bool)
        assert np.all(is_ntc[core])
        control_indices=np.flatnonzero(core&np.isfinite(cells)&(cells>0))
        assert len(control_indices)==514 and not np.intersect1d(target_indices,control_indices).size
        selected_indices=np.sort(np.r_[target_indices,control_indices])
        selected_X=handle['X'][selected_indices,:].astype(np.float32)
        bad=~np.isfinite(selected_X);br,bc=np.where(bad)
        nonfinite={'positive_inf':int(np.isposinf(selected_X).sum()),'negative_inf':int(np.isneginf(selected_X).sum()),
                   'nan':int(np.isnan(selected_X).sum()),'affected_rows':int(bad.any(axis=1).sum()),'affected_columns':int(bad.any(axis=0).sum())}
        pd.DataFrame({'source_row_index':selected_indices[br],'construct_id':obs.iloc[selected_indices[br]].gene_transcript.to_numpy(dtype=str),
                      'column_index':bc,'transcript_id':transcript_ids[bc],'transcript_symbol':transcript_symbols[bc],
                      'source_value':selected_X[br,bc]}).to_csv(out/'source_nonfinite_entries.csv',index=False)
        selected_X[bad]=np.nan
    local={int(j):i for i,j in enumerate(selected_indices)}
    control_X=selected_X[[local[int(i)] for i in control_indices]]
    assert np.isfinite(control_X).all()
    control_cells=cells[control_indices]
    control_mean=np.average(control_X.astype(np.float64),axis=0,weights=control_cells).astype(np.float32)
    feature_index={name:i for i,name in enumerate(transcript_ids)}
    X=np.empty((len(available),8248),dtype=np.float32);qualities=[];constructs=[];target_columns=[]
    metadata_fields=['UMI_count_unfiltered','control_expr','fold_expr','pct_expr','mitopercent','z_gemgroup_UMI',
                     'cnv_score_z','TE_ratio','mean_leverage_score','std_leverage_score','anderson_darling_counts','mann_whitney_counts']
    for i,record in enumerate(available):
        indices=group_indices[i];weights=cells[indices];block=selected_X[[local[int(j)] for j in indices]]
        X[i]=np.average(block.astype(np.float64),axis=0,weights=weights).astype(np.float32)
        response=X[i].astype(np.float64)-control_mean.astype(np.float64)
        col=feature_index.get(record['target_ensembl_id'],-1);target_columns.append(col)
        q={'row_index':i,'hgnc_id':record['hgnc_id'],'approved_symbol':record['approved_symbol'],
           'original_parpi_symbol':record['screen_symbol'],'replogle_symbols':record['replogle_symbols'],
           'target_ensembl_id':record['target_ensembl_id'],'construct_count':len(indices),'num_cells_filtered':float(weights.sum()),
           'num_cells_unfiltered':int(obs.iloc[indices].num_cells_unfiltered.sum()),
           'response_rms_z_vs_core_control':float(np.sqrt(np.nanmean(response**2))),
           'response_mean_abs_z_vs_core_control':float(np.nanmean(abs(response))),
           'response_max_abs_z_vs_core_control':float(np.nanmax(abs(response))),
           'target_expression_column_index':col,'target_expression_column_present':col>=0,
           'target_self_z':float(X[i,col]) if col>=0 else np.nan,
           'target_self_z_vs_control':float(response[col]) if col>=0 else np.nan,
           'finite_expression_fraction':float(np.isfinite(X[i]).mean()),'expression_missing_fraction':float((~np.isfinite(X[i])).mean()),
           'expression_missing_count':int((~np.isfinite(X[i])).sum()),'target_self_missing':col<0 or not np.isfinite(X[i,col]),
           'source_nonfinite_count':int((~np.isfinite(block)).sum()),
           'primary_RNA_ge100':record['primary_RNA_ge100'],'sensitivity_RNA_ge50':record['sensitivity_RNA_ge50']}
        for field in metadata_fields:q['source_'+field+'_weighted']=weighted_available(obs.iloc[indices][field].to_numpy(),weights)
        fold=obs.iloc[indices].fold_expr.to_numpy(dtype=np.float64);pct=obs.iloc[indices].pct_expr.to_numpy(dtype=np.float64)
        ok=np.isfinite(fold)&np.isfinite(pct)
        if ok.any():assert np.allclose(pct[ok],fold[ok]-1,rtol=1e-10,atol=1e-10)
        q['target_knockdown_fraction_estimate']=1.-q['source_fold_expr_weighted']
        q['fold_expr_cell_weight_fraction_available']=float(weights[np.isfinite(fold)].sum()/weights.sum())
        q['within_gene_construct_rms_spread']=float(np.sqrt(np.average(np.nanmean((block.astype(np.float64)-X[i])**2,axis=1),weights=weights))) if len(indices)>1 else np.nan
        cors=[]
        for first in range(len(indices)):
            for second in range(first+1,len(indices)):
                ok=np.isfinite(block[first])&np.isfinite(block[second]);cors.append(float(np.corrcoef(block[first,ok],block[second,ok])[0,1]))
        q['within_gene_construct_mean_pearson']=float(np.mean(cors)) if cors else np.nan
        qualities.append(q)
        for index in indices:
            c=obs.iloc[index].to_dict();c.update(source_row_index=int(index),hgnc_id=record['hgnc_id'],approved_symbol=record['approved_symbol'],aggregate_weight=float(cells[index]/weights.sum()));constructs.append(c)
    quality=pd.DataFrame(qualities);mapping=pd.DataFrame(mapping)
    assert np.isfinite(X).any(axis=1).all() and not np.isinf(X).any()
    gids=np.asarray([v['hgnc_id'] for v in available],dtype=str);symbols=np.asarray([v['approved_symbol'] for v in available],dtype=str)
    np.savez_compressed(out/'gene_expression.npz',gene_ids=gids,approved_symbols=symbols,symbols=symbols,X=X,
        missing_mask=~np.isfinite(X),target_transcript_indices=np.asarray(target_columns,dtype=np.int64),
        num_cells_filtered=quality.num_cells_filtered.to_numpy(dtype=np.float64),transcript_ids=transcript_ids,
        transcript_ensembl_ids=transcript_ids,transcript_symbols=transcript_symbols,transcript_names=transcript_symbols,
        control_mean=control_mean,scale=np.asarray('author_UMI_scaled_gemgroup_control_z_pseudobulk'),
        control_definition=np.asarray('514 author core_control NTC constructs weighted by filtered-cell count'))
    quality.to_csv(out/'gene_quality.csv',index=False);mapping.to_csv(out/'gene_mapping_coverage.csv',index=False)
    mapping[mapping.primary_RNA_ge100].sort_values('hgnc_id').to_csv(out/'candidate_primary_genes.csv',index=False)
    pd.DataFrame(constructs).to_csv(out/'construct_quality.csv',index=False)
    obs.iloc[control_indices].to_csv(out/'control_quality.csv',index=False)
    pd.DataFrame({'column_index':np.arange(8248),'transcript_id':transcript_ids,'transcript_symbol':transcript_symbols}).to_csv(out/'transcript_metadata.csv',index=False)
    old=np.load(args.atr_reference/'data/gene_expression.npz',allow_pickle=False)
    oldids={v:i for i,v in enumerate(old['gene_ids'])};common=[(i,oldids[g]) for i,g in enumerate(gids) if g in oldids]
    ix,jx=np.asarray(common).T
    assert np.array_equal(X[ix],old['X'][jx],equal_nan=True)
    assert np.array_equal(control_mean,old['control_mean'])
    assert np.array_equal(np.asarray(target_columns)[ix],old['target_transcript_indices'][jx])
    assert np.array_equal(quality.num_cells_filtered.to_numpy()[ix],old['num_cells_filtered'][jx])
    report={'status':'PASS','raw_screen_counts_opened':False,'drug_target_values_read':0,'no_PCA_or_model_fit':True,
            'source_sha256':SOURCE_SHA256,'source_md5':OFFICIAL_MD5,'source_size':SOURCE_BYTES,
            'hgnc_sha256':sha(raw/'hgnc_complete_set.txt'),'guide_fasta_sha256':sha(fasta),
            'source_X_shape':[11258,8248],'gene_expression_shape':list(X.shape),'target_constructs':len(target_indices),
            'control_constructs':len(control_indices),'control_cells_filtered':float(control_cells.sum()),
            'library_target_genes':543,'mapped_HGNC_genes':int(mapping.hgnc_id.ne('').sum()),
            'RNA_available_genes':len(available),'primary_RNA_ge100_genes':int(mapping.primary_RNA_ge100.sum()),
            'sensitivity_RNA_ge50_genes':int(mapping.sensitivity_RNA_ge50.sum()),
            'mapping_failures':mapping.loc[mapping.hgnc_id.eq(''),['screen_symbol','mapping_type']].to_dict('records'),
            'source_nonfinite_counts':nonfinite,'aggregated_missing_entries':int((~np.isfinite(X)).sum()),
            'exact_overlap_with_original_ATR':{'genes':len(common),'X_all_values_identical_including_missingness':True,
                'control_mean_identical':True,'target_transcript_columns_identical':True,'cell_counts_identical':True},
            'selection_rule':'Approved HGNC symbols or unique previous symbols; no ambiguous/alias-only substitution. RNA cells >=100 primary, >=50 optional input-quality sensitivity. Screen eligibility still requires separate T0 QC.',
            'RNA_aggregation':'Original source normalized scale, all 8248 columns. Filtered-cell-weighted arithmetic mean in float64, store float32. Source nonfinite -> NaN, propagates to aggregate; no imputation or capping. Core-control mean supplied separately.',
            'scope':'Full PARPi guide-library mapping; the former 103/78 ATR-overlap cohorts are secondary subsets only.',
            'versions':{'python':sys.version.split()[0],'numpy':np.__version__,'pandas':pd.__version__,'h5py':h5py.__version__}}
    report['outputs_sha256']={p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file()}
    report['code_sha256']=sha(__file__);write_json(out/'extraction_manifest.json',report)
    print(json.dumps({k:report[k] for k in ['status','gene_expression_shape','RNA_available_genes','primary_RNA_ge100_genes','exact_overlap_with_original_ATR']},indent=2))


if __name__=='__main__':main()
