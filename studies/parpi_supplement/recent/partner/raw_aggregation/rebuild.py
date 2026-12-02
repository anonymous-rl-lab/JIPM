"""Restore base train-only Rho and the measured single controls from GEO."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
from extract_geo_rho import HASHES,run,sha
from make_single_anchors import build as make_singles

HERE=Path(__file__).resolve().parent
HOST='https://ftp.ncbi.nlm.nih.gov/geo/series/GSE284nnn/GSE284018/suppl/'
def source_file(name, root):
    path=root/name
    if not path.exists():
        tmp=path.with_suffix(path.suffix+'.partial')
        with urllib.request.urlopen(HOST+name,timeout=180) as src,tmp.open('wb') as dest:
            shutil.copyfileobj(src,dest,1024*1024)
        if sha(tmp)!=HASHES[name]: raise ValueError('Source checksum failed: '+name)
        tmp.replace(path)
    if sha(path)!=HASHES[name]: raise ValueError('Source checksum failed: '+name)

def run_year(year, root, truth_dir):
    qc=root/f't0_{year}'
    old=qc/'t0_qc_audit.json'
    if not old.exists():
        subprocess.run([sys.executable,str(HERE/'audit_t0.py'),'--raw',str(root/f'GSE284018_read_counts{year}.txt.gz'),'--fasta',str(root/'GSE284018_sgRNA_reference_library.fasta.gz'),'--rna-coverage',str(root/'gene_mapping_coverage.csv'),'--output',str(qc)],check=True)
    rec=json.loads(old.read_text())
    if rec['source_sha256']!=HASHES[f'GSE284018_read_counts{year}.txt.gz'] or any(sha(qc/k)!=v for k,v in rec['output_sha256'].items()):
        raise ValueError('Cached T0 cohort checksum failed')
    run(year,root,qc,truth_dir/f'truth_{year}.csv.gz' if truth_dir else None)
    make_singles(root,root,root,year)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--truth-dir',type=Path,help='Archive folder with truth_2022.csv.gz and truth_2023.csv.gz for optional label checks.')
    parser.add_argument('--single-table',type=Path,help='Archive partner_singles.csv, for an optional verification only.')
    args=parser.parse_args();root=args.out.resolve();root.mkdir(exist_ok=True,parents=True)
    split = root / 'initial_pair_split.csv'
    series = HERE.parents[3] / 'correspondence' / 'parpi'
    source = series / 'data/original/2022/data/full_split_with_QC.csv'
    if not source.is_file():
        subprocess.run([sys.executable, str(series / 'restore_inputs.py'), '--match',
                        'data/original/2022/data/full_split_with_QC.csv'], check=True)
    cols = ['row_id', 'hgnc_a', 'hgnc_b', 'pair_id', 'group']
    split.write_bytes(pd.read_csv(source, usecols=cols)[cols].to_csv(index=False).encode())
    if sha(split) != '99072cdd9c1a77942d22297a9d8da0c8522721f3042dd963a51a3313e81e9b79':
        raise ValueError('PARPi source split list differs from the original registry')
    name = 'gene_mapping_coverage.csv'
    (root / name).write_bytes(gzip.decompress((HERE / (name+'.gz')).read_bytes()))
    with ThreadPoolExecutor(5) as pool:list(pool.map(lambda name:source_file(name,root),HASHES))
    for year in [2022,2023]:run_year(year,root,args.truth_dir)
    report={}
    if args.single_table:
        old=pd.read_csv(args.single_table,float_precision='round_trip')
        for year in [2022,2023]:
            f=pd.read_csv(root/f'anchor_singles_{year}.csv',float_precision='round_trip')
            for rep in [1,2]:
                orig=old.loc[(old.batch==year)&(old.input_rep==rep),['partner_id','partner_single']]
                p=f[['hgnc_id',f'anchor_rho{rep}']].rename(columns={'hgnc_id':'partner_id',f'anchor_rho{rep}':'new_rho'})
                check=orig.merge(p,on='partner_id',validate='one_to_one',how='outer',indicator=True)
                assert check._merge.eq('both').all()
                assert check.partner_single.isna().equals(check.new_rho.isna())
                maximum=(check.partner_single-check.new_rho).abs().max()
                assert maximum<1e-12
                report[f'{year}_R{rep}']={'all_genes':len(check),'both_guides_measured':int(check.new_rho.notna().sum()),'max_abs_error':float(maximum)}
    if args.truth_dir:
        report['cross_year_query_overlap']={}
        for y in [2022,2023]:
            training=set(pd.read_csv(root/f'base_train_{y}.csv.gz',usecols=['pair_id']).pair_id)
            for t in [2022,2023]:
                keys=set(pd.read_csv(args.truth_dir/f'truth_{t}.csv.gz',usecols=['pair_id']).pair_id)
                n=len(keys & training);assert n==0
                report['cross_year_query_overlap'][f'train_{y}_query_{t}']=n
    (root/'raw_control_audit.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
