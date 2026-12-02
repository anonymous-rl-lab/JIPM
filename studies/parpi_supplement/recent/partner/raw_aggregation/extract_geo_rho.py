"""Rebuild author-defined Rho for frozen base training pairs from GEO guide phenotypes.

Usage: python extract_geo_rho.py YEAR --root PATH [--qc PREBUILT_T0_DIRECTORY]
    [--truth PATH_TO_ARCHIVED_YEAR_TRUTH.csv.gz]
Run archived audit_t0.py for the year first. Its only count inputs are T0.R1/R2.
Compare the frozen candidate labels separately. They are not included in the train export.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

HASHES={
    'GSE284018_phenotypes2022.txt.gz':'4b9a8c7e817723549bb13f21542a69e341fb2966b112ea59b1b104dba118999a',
    'GSE284018_phenotypes2023.txt.gz':'dffbe98020aa0144b31e982c8e7e75df66c72db35ea0c03d13d6881b3f1bd361',
    'GSE284018_read_counts2022.txt.gz':'2b2b14f757adfb6f9a1fffe9850bbaf98696693922bd78f2fb37b9d3ed634842',
    'GSE284018_read_counts2023.txt.gz':'8570b6678b6f04199e788addad6cd6a77de54d414bda4830c242b9cea39ceb28',
    'GSE284018_sgRNA_reference_library.fasta.gz':'fd121321ab2c2e5642d61e00c893cd9dcee8ccac1d8e4aa189bf30d7dd279f18',
}
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        while chunk:=f.read(4*1024*1024): h.update(chunk)
    return h.hexdigest()

def run(year,root,qc,truth_path):
    official=root/f'GSE284018_phenotypes{year}.txt.gz'
    counts=root/f'GSE284018_read_counts{year}.txt.gz'
    for path in [official,counts,root/'GSE284018_sgRNA_reference_library.fasta.gz']:
        assert sha(path)==HASHES[path.name],path
    split=pd.read_csv(root/'initial_pair_split.csv')
    q=pd.read_csv(qc/'pair_qc_primary_RNA.csv')
    plan=q[q.eligible].merge(split,on=['hgnc_a','hgnc_b'],validate='one_to_one')
    plan=plan[['hgnc_a','hgnc_b','gene_a','gene_b','screen_symbol_a','screen_symbol_b','pair_id','group','n_constructs']]
    assert plan.pair_id.is_unique
    t0=np.load(qc/'t0_counts.npz',allow_pickle=False)
    guides=t0['guide_ids']
    mapping=pd.Series(np.arange(len(guides)),index=guides).to_dict()
    cats=pd.read_csv(root/'gene_mapping_coverage.csv').dropna(subset=['hgnc_id']).set_index('screen_symbol').hgnc_id
    ids=pd.Index(sorted(set(split.hgnc_a)|set(split.hgnc_b))).astype(str)
    gids=ids.get_indexer([cats.get(g.split('_')[0],'') for g in guides])
    a=ids.get_indexer(plan.hgnc_a);b=ids.get_indexer(plan.hgnc_b)
    assert np.all(a<b)
    valid=(t0['t0_rep1']>=50)&(t0['t0_rep2']>=50)
    fieldnames=['Rho.R1','Rho.R2','Gamma.R1','Gamma.R2','Tau.R1','Tau.R2']
    features=pd.read_csv(official,sep='\t',usecols=['FirstPosition','SecondPosition',*fieldnames],dtype={'FirstPosition':'category','SecondPosition':'category'})
    x=features.FirstPosition.map(mapping).to_numpy(dtype=int)
    y=features.SecondPosition.map(mapping).to_numpy(dtype=int)
    assert len(np.unique(x*len(guides)+y))==len(features)
    mask=valid[x,y]&(gids[x]>=0)&(gids[y]>=0)
    features=features.loc[mask,fieldnames].copy()
    a1,b1=gids[x[mask]],gids[y[mask]]
    features['key']=np.minimum(a1,b1)*len(ids)+np.maximum(a1,b1)
    values=features.groupby('key')[fieldnames].agg('mean')
    values.columns=['rho1','rho2','gamma1','gamma2','tau1','tau2']
    values['n_official_constructs']=features.groupby('key')['Rho.R1'].count()
    plan['key']=a*len(ids)+b
    joined=plan.join(values,on='key',validate='one_to_one').drop(columns=['key','screen_symbol_a','screen_symbol_b'])
    train=joined.loc[joined.group.isin(['train','development'])].copy().sort_values('pair_id')
    assert len(train)=={2022:36807,2023:35408}[year]
    assert np.isfinite(train[['rho1','rho2']].to_numpy()).all()
    assert (train.n_constructs>=train.n_official_constructs).all()
    qc_report=json.loads((qc/'t0_qc_audit.json').read_text())
    assert qc_report['source_sha256']==HASHES[counts.name] and qc_report['endpoint_numeric_fields_parsed']==0
    out=root/f'base_train_{year}.csv.gz'
    train.to_csv(out,index=False,float_format='%.17g',compression={'method':'gzip','mtime':0})
    summary={'year':year,'train_rows':len(train),'train_groups':train.group.value_counts().to_dict(),'n_complete_guide_overlap':int(train.n_official_constructs.eq(train.n_constructs).sum()),'n_guide_rho_rows_full':int(len(x)),'eligible_count_rows':len(joined),'sha256':sha(out),'geo_files':{p.name:HASHES[p.name] for p in [official,counts]}}
    if truth_path:
        truth=pd.read_csv(truth_path,float_precision='round_trip')
        chk=truth.merge(joined.loc[joined.group.eq('primary_pair_test'),['pair_id','rho1','rho2']],on='pair_id',how='outer',indicator=True,validate='one_to_one',suffixes=['_released','_raw'])
        assert chk._merge.eq('both').all()
        error={c:float(np.abs(chk[c+'_released']-chk[c+'_raw']).max()) for c in ['rho1','rho2']}
        assert max(error.values())<1e-12
        summary.update({'evaluation_pairs_checked':len(chk),'target_guide_rebuild_max_error':error,'train_test_overlap':len(set(train.pair_id)&set(truth.pair_id))})
    (root/f'raw_receipt_{year}.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('year',type=int,choices=[2022,2023]);p.add_argument('--root',type=Path,default=Path('.'));p.add_argument('--qc',type=Path);p.add_argument('--truth',type=Path);a=p.parse_args()
    run(a.year,a.root,a.qc or a.root/f't0_{a.year}',a.truth)
