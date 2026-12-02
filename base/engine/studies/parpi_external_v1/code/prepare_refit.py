#!/usr/bin/env python3
"""Create a fresh fitting workspace and rebuild exact scientific inputs.

Historical completion files, test targets and fitted models are not installed
as fresh run results. Original provenance records are retained separately.
"""
from pathlib import Path
import argparse, hashlib, json, os, shutil, subprocess, sys

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def cp(src,dest):dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dest)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-dir',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--workdir',type=Path,required=True);p.add_argument('--raw-dir',type=Path)
    p.add_argument('--download',action='store_true');a=p.parse_args()
    source=a.source_dir.resolve();work=a.workdir.resolve()
    if work.exists() and any(work.iterdir()):raise ValueError('Use an empty fitting workspace')
    work.mkdir(parents=True,exist_ok=True)
    for folder in ['code','external_models','external_convergence','external_sources','protocol']:
        for src in (source/folder).rglob('*'):
            if src.is_file() and '__pycache__' not in src.parts and src.suffix not in ['.pyc','.pdf']:
                cp(src,work/src.relative_to(source))
    for src in (source/'parp_data').glob('*.py'):cp(src,work/src.relative_to(source))
    for name in ['run_external.py','run_external_converged.py','freeze_protocol.py','requirements.txt']:
        if (source/name).is_file():cp(source/name,work/name)
    for name in ['PARPi_download_manifest.json','RNA_HGNC_download_manifest.json']:
        cp(source/'raw'/name,work/'raw'/name)
    for src in (source/'parp_data/rna').iterdir():
        if src.suffix in ['.csv','.json']:cp(src,work/src.relative_to(source))
    for year in ['2023','2022']:
        cp(source/f'parp_data/t0_{year}/t0_qc_audit.json',work/f'parp_data/t0_{year}/t0_qc_audit.json')
    raw=a.raw_dir.resolve() if a.raw_dir else work/'raw'
    cmd=[sys.executable,str(work/'code/fetch_sources.py'),'--root',str(work),'--raw-dir',str(raw)]
    if a.download:cmd.append('--download')
    subprocess.run(cmd,check=True)
    if raw!=work/'raw':
        for name in ['GSE284018_read_counts2023.txt.gz','GSE284018_read_counts2022.txt.gz',
                     'GSE284018_sgRNA_reference_library.fasta.gz','GSE284018_family.soft.gz','K562_gwps_normalized_bulk_01.h5ad']:
            (work/'raw'/name).symlink_to(raw/name)
    def run(*args):subprocess.run([sys.executable,*map(str,args)],check=True,cwd=work)
    run(work/'code/rebuild_rna.py','--source',work/'raw/K562_gwps_normalized_bulk_01.h5ad',
        '--mapping-dir',work/'parp_data/rna','--output',work/'parp_data/rna/gene_expression.npz')
    protocol=work/'protocol/experiment_protocol.json';ph=sha(protocol);audit={'status':'PASS','protocol_sha256':ph,'batches':{}}
    for year in ['2023','2022']:
        qctemp=work/f'validation/t0_{year}';qc=work/f'parp_data/t0_{year}'
        run(work/'parp_data/audit_t0.py','--raw',work/f'raw/GSE284018_read_counts{year}.txt.gz',
            '--fasta',work/'raw/GSE284018_sgRNA_reference_library.fasta.gz',
            '--rna-coverage',work/'parp_data/rna/gene_mapping_coverage.csv','--output',qctemp)
        if sha(qctemp/'t0_qc_audit.json')!=sha(qc/'t0_qc_audit.json'):
            raise ValueError('T0-only reconstruction changed: '+year)
        for src in qctemp.iterdir():cp(src,qc/src.name)
        data=work/f'parp_data/{year}/data'
        run(work/'parp_data/prepare_functional.py','--protocol',protocol,'--protocol-sha256',ph,
            '--pair-split',work/'protocol/initial_pair_split.csv','--raw',work/f'raw/GSE284018_read_counts{year}.txt.gz',
            '--qc-dir',qc,'--rna-dir',work/'parp_data/rna','--output',data)
        archived=source/f'references/input_audits/{year}.json'
        if not archived.exists():archived=source/f'parp_data/{year}/data/access_audit.json'
        expected=json.loads(archived.read_text())
        rebuilt=json.loads((data/'access_audit.json').read_text())
        if rebuilt['output_sha256']!=expected['output_sha256']:raise ValueError('Scientific input byte hashes differ: '+year)
        if rebuilt['heldout_drug_double_numeric_fields_parsed']!=0:raise ValueError('Rebuild exposed held-out target values')
        audit['batches'][year]={'all_scientific_inputs_byte_identical':True,
                              'output_sha256':rebuilt['output_sha256'],'heldout_drug_double_numeric_fields_parsed':0}
    audit.update(gene_expression_sha256=sha(work/'parp_data/rna/gene_expression.npz'),
                 fresh_fitting_has_run=False,historical_completions_installed=False)
    (work/'input_rebuild_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps({'status':'PASS','workdir':str(work),'full_inputs_exact':True,'fresh_fitting_has_run':False},indent=2))

if __name__=='__main__':main()
