"""Summarize official GEO per-construct sensitization within v41's matched constructs."""
import argparse
from pathlib import Path
import json
import pandas as pd


def build(official_dir, parp_data, dest, year):
    input_folder = parp_data / str(year) / 'data'
    features = pd.read_csv(input_folder / 'eligible_features.csv', usecols=['row_id','pair_id','hgnc_a','hgnc_b','gene_a','gene_b','group','n_constructs','rep1_ut_ab','rep2_ut_ab'])
    ledger = pd.read_csv(input_folder / 'eligible_double_constructs.csv', usecols=['row_id','guide_a','guide_b'])
    assert not ledger.duplicated(['guide_a','guide_b']).any()
    cols=['FirstPosition','SecondPosition','Rho.R1','Rho.R2','Gamma.R1','Gamma.R2']
    phen = pd.read_csv(official_dir / f'GSE284018_phenotypes{year}.txt.gz',sep='\t',usecols=cols,dtype={'FirstPosition':'category','SecondPosition':'category'})
    available=phen.drop_duplicates(['FirstPosition','SecondPosition'])
    assert len(available)==len(phen)
    hits=ledger.merge(phen,how='left',left_on=['guide_a','guide_b'],right_on=['FirstPosition','SecondPosition'],validate='one_to_one')
    fields=cols[2:]
    assert (hits[fields].notna().eq(hits['Rho.R1'].notna(),axis=0)).all().all()
    y=hits.groupby('row_id')[fields].mean().rename(columns={'Rho.R1':'rho1','Rho.R2':'rho2','Gamma.R1':'gamma1','Gamma.R2':'gamma2'})
    n=hits.groupby('row_id')['Rho.R1'].count().rename('n_official_constructs')
    df=features.merge(y.join(n),how='left',on='row_id',validate='one_to_one')
    df.insert(0,'year',year)
    df.to_csv(dest/f'rho_pairs_{year}.csv.gz',index=False)
    w=df[df.group=='primary_pair_test'].copy()
    w.to_csv(dest/f'rho_warm_{year}.csv',index=False)
    coverage={'all_eligible':len(df),'warm':len(w),'warm_with_official_labels':int(w.rho1.notna().sum()),'warm_overlap_all_constructs':int((w.n_official_constructs==w.n_constructs).sum()),'warm_official_construct_hist':{str(k):int(v) for k,v in w.n_official_constructs.value_counts().sort_index().items()}}
    print(year,coverage,flush=True)
    return coverage

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('official_dir',type=Path);p.add_argument('parp_data',type=Path);p.add_argument('dest',type=Path)
    args=p.parse_args(); args.dest.mkdir(parents=True,exist_ok=True)
    out={year:build(args.official_dir,args.parp_data,args.dest,year) for year in (2023,2022)}
    (args.dest/'coverage.json').write_text(json.dumps(out,indent=2))
