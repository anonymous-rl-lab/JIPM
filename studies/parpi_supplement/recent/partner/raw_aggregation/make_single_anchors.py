"""Build per-gene official Rho by averaging NT construct orientations within a guide,
then equally averaging the two guides for each primary-eligible gene."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd


def build(official_dir, parp_data, dest, year):
    t0_dir = parp_data / f't0_{year}'
    eligible = pd.read_csv(t0_dir / 'gene_qc.csv').query('primary_RNA_and_single_T0_QC')
    guides = pd.read_csv(t0_dir / 'guide_qc.csv').query('eligible').merge(
        eligible[['screen_symbol','hgnc_id','approved_symbol']], on='screen_symbol',
        validate='many_to_one')
    assert guides.groupby('hgnc_id').guide_id.nunique().eq(2).all()
    t0 = np.load(t0_dir / 't0_counts.npz',allow_pickle=False)
    gi={s:i for i,s in enumerate(t0['guide_ids'])}
    valid=(t0['t0_rep1']>=50)&(t0['t0_rep2']>=50)
    columns=['FirstPosition','SecondPosition','Rho.R1','Rho.R2']
    chunks=[]
    for block in pd.read_csv(official_dir/f'GSE284018_phenotypes{year}.txt.gz',
                             sep='\t',usecols=columns,chunksize=100000):
        left=block.FirstPosition.str.startswith('non-targeting_')
        right=block.SecondPosition.str.startswith('non-targeting_')
        sub=block.loc[left^right].copy()
        i,j=sub.FirstPosition.map(gi),sub.SecondPosition.map(gi)
        sub=sub.loc[valid[i,j]].copy()
        sub['guide_id']=np.where(sub.FirstPosition.str.startswith('non-targeting_'),sub.SecondPosition,sub.FirstPosition)
        sub['target_first']=sub.FirstPosition.eq(sub.guide_id)
        chunks.append(sub)
    single=pd.concat(chunks,ignore_index=True).merge(guides[['guide_id','hgnc_id','approved_symbol']],on='guide_id',validate='many_to_one')
    per_guide=single.groupby(['hgnc_id','approved_symbol','guide_id'],as_index=False).agg(rho1=('Rho.R1','mean'),rho2=('Rho.R2','mean'),n_constructs=('target_first','size'),n_target_first=('target_first','sum'))
    per_gene=per_guide.groupby(['hgnc_id','approved_symbol'],as_index=False).agg(anchor_rho1=('rho1','mean'),anchor_rho2=('rho2','mean'),n_avail_guides=('guide_id','nunique'),n_single_constructs=('n_constructs','sum'),min_single_guide_constructs=('n_constructs','min'))
    out=eligible[['hgnc_id','approved_symbol']].merge(per_gene,how='left',on=['hgnc_id','approved_symbol'],validate='one_to_one')
    out.loc[out.n_avail_guides.ne(2),['anchor_rho1','anchor_rho2']]=np.nan
    out.to_csv(dest/f'anchor_singles_{year}.csv',index=False)
    return {'eligible':len(out),'two_guides':int(out.n_avail_guides.eq(2).sum()),'missing':int(out.anchor_rho1.isna().sum()),'min_positive_constructs_per_guide':int(per_guide.n_constructs.min())}

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('official_dir',type=Path); parser.add_argument('parp_data',type=Path); parser.add_argument('dest',type=Path)
    a=parser.parse_args(); c={y:build(a.official_dir,a.parp_data,a.dest,y) for y in (2023,2022)}
    (a.dest/'coverage_singles.json').write_text(json.dumps(c,indent=2))
    print(c)
