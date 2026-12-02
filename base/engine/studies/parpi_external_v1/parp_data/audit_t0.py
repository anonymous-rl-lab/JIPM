#!/usr/bin/env python3
"""Audit guide identity and T0-only QC for PARPi; never parse endpoint columns."""
from pathlib import Path
from collections import defaultdict, Counter
import argparse, csv, gzip, hashlib, itertools, json
import numpy as np
import pandas as pd

HEADER=['FirstPosition','SecondPosition','T0.R1','T0.R2','DMSO.R1','DMSO.R2','NIRAP.R1','NIRAP.R2']
CONTRACT={'construct_t0_min_each_rep':50,'pair_min_constructs':4,'pair_min_guides_each_gene':2,
          'pair_min_constructs_each_orientation':1,'single_min_constructs_each_guide':8,
          'single_min_distinct_ntc_each_guide':4,'single_min_constructs_each_orientation_each_guide':2,
          'ntc_min_constructs':20,'ntc_min_distinct_guides':4}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(4*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,required=True);p.add_argument('--fasta',type=Path,required=True)
    p.add_argument('--rna-coverage',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();out=a.output.resolve()
    if out.exists() and any(out.iterdir()):raise ValueError('Use an empty output directory')
    out.mkdir(parents=True,exist_ok=True)
    with gzip.open(a.fasta,'rt') as stream:guides=[s[1:].strip() for s in stream if s.startswith('>')]
    assert len(guides)==len(set(guides))==1141
    gi={g:i for i,g in enumerate(guides)};symbols=[g.split('_')[0] for g in guides]
    genes=defaultdict(list)
    for i,s in enumerate(symbols):genes[s].append(i)
    ntc=np.asarray(genes.pop('non-targeting'),int)
    assert len(ntc)==55 and len(genes)==543 and all(len(v)==2 for v in genes.values())
    t01=np.full((len(guides),len(guides)),-1,dtype=np.int32);t02=t01.copy()
    n=0
    with gzip.open(a.raw,'rt',newline='') as stream:
        rows=csv.reader(stream,delimiter='\t');header=next(rows)
        if header!=HEADER:raise ValueError(('Raw schema differs',header))
        for values in rows:
            if len(values)!=8:raise ValueError('Expected eight fields')
            i,j=gi[values[0]],gi[values[1]]
            if t01[i,j]>=0:raise ValueError('Duplicate ordered guide-pair row')
            # Endpoint strings are not converted, summarized, filtered or saved.
            x,y=int(values[2]),int(values[3])
            if not(0<=x<2**31 and 0<=y<2**31):raise ValueError('Invalid T0 count')
            t01[i,j]=x;t02[i,j]=y;n+=1
    valid=(t01>=50)&(t02>=50)
    control=valid[np.ix_(ntc,ntc)];control_guides=int(np.sum(control.any(axis=0)|control.any(axis=1)))
    assert int(control.sum())>=20 and control_guides>=4
    coverage=pd.read_csv(a.rna_coverage).fillna('').set_index('screen_symbol')
    gene_rows=[];guide_rows=[];gene_ok={}
    for symbol,indices in sorted(genes.items()):
        pass_guides=[]
        for guide in indices:
            forward=valid[guide,ntc];reverse=valid[ntc,guide]
            distinct=int(np.sum(forward|reverse));n0=int(reverse.sum());n1=int(forward.sum());total=n0+n1
            good=total>=8 and distinct>=4 and min(n0,n1)>=2
            pass_guides.append(good)
            guide_rows.append({'screen_symbol':symbol,'guide_id':guides[guide],'n_valid':total,'n_distinct_ntc':distinct,
                               'n_target_first':n1,'n_target_second':n0,'eligible':good})
        good=all(pass_guides);gene_ok[symbol]=good
        m=coverage.loc[symbol].to_dict()
        gene_rows.append({'screen_symbol':symbol,**m,'single_gene_T0_QC':good,
                          'primary_RNA_and_single_T0_QC':bool(m['primary_RNA_ge100'] and good)})
    primary=coverage[coverage.primary_RNA_ge100].reset_index().sort_values('hgnc_id')
    pair_rows=[]
    for left,right in itertools.combinations(primary.to_dict('records'),2):
        sa,sb=left['screen_symbol'],right['screen_symbol'];ia=np.asarray(genes[sa]);ib=np.asarray(genes[sb])
        fw=valid[np.ix_(ia,ib)];rv=valid[np.ix_(ib,ia)];count=int(fw.sum()+rv.sum())
        covera=fw.any(axis=1)|rv.any(axis=0);coverb=fw.any(axis=0)|rv.any(axis=1)
        reasons=[]
        if count<4:reasons.append('fewer_than_4_constructs')
        if not(covera.all() and coverb.all()):reasons.append('insufficient_target_guide_coverage')
        if not(fw.any() and rv.any()):reasons.append('missing_orientation')
        if not(gene_ok[sa] and gene_ok[sb]):reasons.append('single_gene_QC')
        pair_rows.append({'hgnc_a':left['hgnc_id'],'hgnc_b':right['hgnc_id'],
                          'gene_a':left['approved_symbol'],'gene_b':right['approved_symbol'],
                          'screen_symbol_a':sa,'screen_symbol_b':sb,'eligible':not reasons,
                          'n_constructs':count,'n_orientation_ab':int(fw.sum()),'n_orientation_ba':int(rv.sum()),
                          'reason':';'.join(reasons)})
    pairs=pd.DataFrame(pair_rows);gene_frame=pd.DataFrame(gene_rows)
    pairs.to_csv(out/'pair_qc_primary_RNA.csv',index=False);gene_frame.to_csv(out/'gene_qc.csv',index=False)
    pd.DataFrame(guide_rows).to_csv(out/'guide_qc.csv',index=False)
    np.savez_compressed(out/'t0_counts.npz',guide_ids=np.asarray(guides,dtype=str),t0_rep1=t01,t0_rep2=t02)
    accepted=pairs[pairs.eligible]
    report={'status':'PASS','source_file':a.raw.name,'source_sha256':sha(a.raw),'guide_fasta_sha256':sha(a.fasta),
            'rna_coverage_sha256':sha(a.rna_coverage),'code_sha256':sha(__file__),'qc_contract':CONTRACT,
            'raw_rows':n,'guide_library_size':len(guides),'absent_ordered_guide_pairs':int((t01<0).sum()),
            'T0_numeric_fields_parsed':2*n,'endpoint_numeric_fields_parsed':0,'no_targets_derived':True,
            'all_library_genes':len(genes),'all_genes_passing_single_T0_QC':int(gene_frame.single_gene_T0_QC.sum()),
            'primary_RNA_genes':len(primary),'primary_RNA_genes_passing_single_T0_QC':int(gene_frame.primary_RNA_and_single_T0_QC.sum()),
            'primary_RNA_pairs_before_T0_QC':len(pairs),'primary_RNA_pairs_after_T0_QC':len(accepted),
            'genes_in_eligible_pairs':len(set(accepted.hgnc_a)|set(accepted.hgnc_b)),
            'NTC_constructs_designed':int(np.sum(t01[np.ix_(ntc,ntc)]>=0)),
            'NTC_constructs_T0_qualified':int(control.sum()),'NTC_distinct_qualified_guides':control_guides,
            'pair_exclusion_reasons':pairs.loc[~pairs.eligible,'reason'].value_counts().to_dict(),
            'pair_qualified_construct_histogram':{str(k):int(v) for k,v in pairs.n_constructs.value_counts().sort_index().items()},
            'T0_quantiles':{f'rep{rep}':{str(q):float(np.quantile(x[x>=0],q)) for q in [0,.01,.05,.25,.5,.75,.95,.99,1]}
                            for rep,x in [(1,t01),(2,t02)]},
            'scope':'RNA>=100 candidate full-screen cohort, input/T0-defined eligibility only; no pair split or label-based cohort selection.'}
    report['output_sha256']={x.name:sha(x) for x in sorted(out.iterdir()) if x.is_file()}
    (out/'t0_qc_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ['status','source_file','raw_rows','primary_RNA_genes_passing_single_T0_QC',
        'primary_RNA_pairs_before_T0_QC','primary_RNA_pairs_after_T0_QC','NTC_constructs_T0_qualified','endpoint_numeric_fields_parsed']},indent=2))


if __name__=='__main__':main()
