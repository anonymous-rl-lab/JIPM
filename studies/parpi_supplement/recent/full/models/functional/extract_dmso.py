"""Build pair features using only GSE284018 input and vehicle count columns.

The output is limited to the requested unordered pairs. Additional double perturbations
from the screen do not enter normalization. Only non-targeting construct controls
define the zero point; each single is matched to both the guide and its position.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

COUNT_COLUMNS = ['FirstPosition', 'SecondPosition', 'T0.R1', 'T0.R2', 'DMSO.R1', 'DMSO.R2']
NT = 'non-targeting'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract(year, raw_dir, candidate_dir, out):
    raw = raw_dir / f'GSE284018_read_counts{year}.txt.gz'
    mapping_file = raw_dir / 'gene_mapping_coverage.csv'
    receipt = json.loads((raw_dir / f't0_{year}/t0_qc_audit.json').read_text())
    actual_hash = sha(raw)
    assert actual_hash == receipt['source_sha256']
    train = pd.read_csv(raw_dir / f'base_train_{year}.csv.gz', usecols=['pair_id','n_constructs'])
    query = pd.read_csv(candidate_dir / f'candidates_{year}.csv.gz', usecols=['pair_id']).pair_id.unique()
    requested = set(train.pair_id) | set(query)
    mapping = pd.read_csv(mapping_file, usecols=['screen_symbol','hgnc_id']).dropna()
    if mapping.screen_symbol.duplicated().any():
        raise ValueError('Ambiguous screen symbol')
    ids = dict(zip(mapping.screen_symbol, mapping.hgnc_id))
    df = pd.read_csv(raw, sep='\t', usecols=COUNT_COLUMNS, dtype={'FirstPosition':'category','SecondPosition':'category'})
    assert df.columns.tolist() == COUNT_COLUMNS
    all_rows = len(df)
    df = df.loc[df['T0.R1'].ge(50) & df['T0.R2'].ge(50)].copy()
    # Prefix up to the first underscore follows the original screen's guide naming.
    gens = {g:g.partition('_')[0] for g in set(df.FirstPosition.cat.categories) | set(df.SecondPosition.cat.categories)}
    g1 = df.FirstPosition.map(gens)
    g2 = df.SecondPosition.map(gens)
    n1, n2 = g1.eq(NT), g2.eq(NT)
    ctl, first, second = n1 & n2, ~n1 & n2, n1 & ~n2
    gid1, gid2 = g1.map(ids), g2.map(ids)
    idx = (~n1 & ~n2 & gid1.notna() & gid2.notna() & gid1.ne(gid2))
    d = df.loc[idx,['FirstPosition','SecondPosition','T0.R1','T0.R2']].copy()
    a = gid1[idx].to_numpy(dtype=str); b = gid2[idx].to_numpy(dtype=str)
    flip = a>b
    d['pair_id']=np.char.add(np.char.add(np.where(flip,b,a),'|'), np.where(flip,a,b))
    d = d[d.pair_id.isin(requested)].copy()
    d['flip'] = gid1.loc[d.index].to_numpy(dtype=str) > gid2.loc[d.index].to_numpy(dtype=str)
    centers = []
    for rep in (1, 2):
        t = df[f'T0.R{rep}'].to_numpy()
        u = df[f'DMSO.R{rep}'].to_numpy()
        logfc = pd.Series(np.log2((u+10.)/(t+10.)), index=df.index)
        center = float(logfc[ctl].median())
        centers.append(center)
        v = logfc - center
        # Source single-control means require a targeting guide in the same position as the double.
        s1 = v[first].groupby(df.loc[first,'FirstPosition'],observed=True).mean()
        s2 = v[second].groupby(df.loc[second,'SecondPosition'],observed=True).mean()
        left = d.FirstPosition.map(s1).to_numpy(dtype=float)
        right = d.SecondPosition.map(s2).to_numpy(dtype=float)
        if not np.isfinite(left).all() or not np.isfinite(right).all():
            raise ValueError('Missing exact single-control match')
        d[f'dmso{rep}'] = v.loc[d.index].to_numpy()
        d[f'epi{rep}'] = d[f'dmso{rep}'] - left - right
        d[f'parA{rep}'] = np.where(d.flip,right,left)
        d[f'parB{rep}'] = np.where(d.flip,left,right)
        d[f'logcoverage{rep}']=np.log2(d[f'T0.R{rep}']+10.)
    if d.duplicated(['FirstPosition','SecondPosition']).any():
        raise ValueError('Duplicate guide pair in original table')
    gp = d.groupby('pair_id',sort=True,observed=True)
    outframe = gp.size().rename('n_constructs').to_frame()
    for rep in (1,2):
        pA,pB=gp[f'parA{rep}'].mean(),gp[f'parB{rep}'].mean()
        outframe[f'dmso{rep}']=gp[f'dmso{rep}'].mean()
        outframe[f'epi{rep}']=gp[f'epi{rep}'].mean()
        outframe[f'single_mean{rep}']=(pA+pB)/2.
        outframe[f'single_gap{rep}']=(pA-pB).abs()
        outframe[f'dispersion{rep}']=gp[f'epi{rep}'].std(ddof=0)
        outframe[f'logcoverage{rep}']=gp[f'logcoverage{rep}'].mean()
    assert set(outframe.index)==requested
    assert np.isfinite(outframe.to_numpy()).all()
    assert (train.set_index('pair_id').n_constructs-outframe.loc[train.pair_id].n_constructs).eq(0).all()
    qc = pd.read_csv(raw_dir / f't0_{year}/pair_qc_primary_RNA.csv', usecols=['hgnc_a','hgnc_b','n_constructs','eligible'])
    qc=qc[qc.eligible].copy()
    qc['pair_id']=qc.hgnc_a+'|'+qc.hgnc_b
    orig = qc.set_index('pair_id').loc[outframe.index].n_constructs
    if not outframe.n_constructs.equals(orig):
        raise ValueError('Mismatch between derived and original counts')
    path=out/f'features_{year}.csv.gz'
    outframe.to_csv(path,compression={'method':'gzip','mtime':0})
    validation = dict(year=year, GEO_ACCESSION='GSE284018', geo_raw_file=raw.name,
        geo_url=f'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE284nnn/GSE284018/suppl/{raw.name}',geo_raw_sha256=actual_hash,
        mapping_sha256=sha(mapping_file),raw_columns=COUNT_COLUMNS,number_raw_rows=all_rows,
        qualified_NTC=int(ctl.sum()),output_sha256=sha(path),n_train_pairs=len(train),n_unique_query_pairs=len(query),
        n_requested=len(requested),n_extracted=len(outframe),n_guide_constructs=len(d),
        n_original_construct_counts_matched=len(orig),n_source_year_target_columns_parsed=0,
        n_target_year_files_read=0,normalization_medians=centers)
    (out/f'dmso_receipt_{year}.json').write_text(json.dumps(validation,indent=2)+'\n')
    print(json.dumps(validation),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,required=True)
    p.add_argument('--candidates',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--year',type=int,nargs='+',default=[2022,2023])
    ar=p.parse_args();ar.out.mkdir(parents=True,exist_ok=True)
    for year in ar.year:extract(year,ar.raw,ar.candidates,ar.out)
