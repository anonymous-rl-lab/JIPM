#!/usr/bin/env python3
"""Rebuild the exact PARPi RNA array from its public source and frozen mapping.

The compact release retains the original, small HGNC resolution, construct-row
mapping and quality tables. Reusing that frozen resolution avoids silently
changing the cohort when the live HGNC complete-set download changes. The full
original extractor remains available for an independent mapping audit.
"""
from pathlib import Path
import argparse, hashlib, json
import h5py
import numpy as np
import pandas as pd

SOURCE_SHA='37e48c474d8b5dead4151f96ea8f5fe7bbe6beb10eeea48685b740c3f74490a2'
EXPECTED_NPZ='2498187fe37d6eda47cdfa8d7a7ab659768a2c9a28f4f431bec164d599092d36'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()
def strings(a):return np.asarray([x.decode() if isinstance(x,bytes) else str(x) for x in a],dtype=str)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--source',type=Path,required=True)
    ap.add_argument('--mapping-dir',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();md=a.mapping_dir
    if sha(a.source)!=SOURCE_SHA:raise ValueError('RNA source SHA-256 changed')
    archived=json.loads((md/'extraction_manifest.json').read_text())
    for name in ['gene_quality.csv','construct_quality.csv','control_quality.csv','gene_mapping_coverage.csv']:
        if sha(md/name)!=archived['outputs_sha256'][name]:raise ValueError('Frozen mapping changed: '+name)
    q=pd.read_csv(md/'gene_quality.csv');c=pd.read_csv(md/'construct_quality.csv')
    with h5py.File(a.source,'r') as h:
        ids=strings(h['obs/gene_transcript'][:]);cells=h['obs/num_cells_filtered'][:].astype(np.float64)
        core=h['obs/core_control'][:].astype(bool);control=np.flatnonzero(core & np.isfinite(cells) & (cells>0))
        if len(control)!=514:raise ValueError('Core-control definition changed')
        cq=pd.read_csv(md/'control_quality.csv')
        if not np.array_equal(ids[control],cq.gene_transcript.to_numpy()):raise ValueError('Control rows changed')
        target=np.sort(c.source_row_index.to_numpy(dtype=int))
        if len(target)!=531 or len(np.unique(target))!=len(target):raise ValueError('Target row mapping changed')
        if not np.array_equal(ids[c.source_row_index.to_numpy(int)],c.gene_transcript.to_numpy()):raise ValueError('Construct identity changed')
        selected=np.sort(np.r_[target,control]);x=h['X'][selected,:].astype(np.float32);x[~np.isfinite(x)]=np.nan
        transcript_ids=strings(h['var/gene_id'][:]);categories=strings(h['var/__categories/gene_name'][:])
        transcript_symbols=categories[h['var/gene_name'][:]]
    local={int(v):i for i,v in enumerate(selected)}
    control_x=x[[local[int(v)] for v in control]]
    if not np.isfinite(control_x).all():raise ValueError('Nonfinite core control')
    control_mean=np.average(control_x.astype(np.float64),axis=0,weights=cells[control]).astype(np.float32)
    X=np.empty((len(q),8248),np.float32);counts=[]
    for i,row in enumerate(q.itertuples()):
        indices=np.sort(c.loc[c.hgnc_id.eq(row.hgnc_id),'source_row_index'].to_numpy(int))
        if not len(indices):raise ValueError('Empty mapped target')
        X[i]=np.average(x[[local[int(v)] for v in indices]].astype(np.float64),axis=0,weights=cells[indices]).astype(np.float32)
        counts.append(float(cells[indices].sum()))
    if not np.array_equal(counts,q.num_cells_filtered.to_numpy(float)):raise ValueError('Cell counts changed')
    gids=np.asarray(q.hgnc_id,dtype=str);symbols=np.asarray(q.approved_symbol,dtype=str)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    if a.output.exists():raise ValueError('Refusing to replace an existing RNA array')
    np.savez_compressed(a.output,gene_ids=gids,approved_symbols=symbols,symbols=symbols,X=X,
        missing_mask=~np.isfinite(X),target_transcript_indices=q.target_expression_column_index.to_numpy(np.int64),
        num_cells_filtered=np.asarray(counts,dtype=np.float64),transcript_ids=transcript_ids,
        transcript_ensembl_ids=transcript_ids,transcript_symbols=transcript_symbols,transcript_names=transcript_symbols,
        control_mean=control_mean,scale=np.asarray('author_UMI_scaled_gemgroup_control_z_pseudobulk'),
        control_definition=np.asarray('514 author core_control NTC constructs weighted by filtered-cell count'))
    actual=sha(a.output)
    if actual!=EXPECTED_NPZ:raise ValueError('Rebuilt RNA array differs: '+actual)
    print(json.dumps({'status':'PASS','source_sha256':SOURCE_SHA,'gene_expression_sha256':actual,
                      'shape':list(X.shape),'full_source_columns':8248,'missing_entries':int(np.isnan(X).sum()),
                      'mode':'Rebuilt all expression values from public source; reused frozen HGNC/construct mapping and quality tables.'},indent=2))

if __name__=='__main__':main()
