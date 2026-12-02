"""Source-isolated listwise replay and within-repeat input masking test."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import pandas as pd


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


WORKER = r'''
import os, sys, runpy
from pathlib import Path
home=Path.cwd().resolve()
system=[Path(x).resolve() for x in (sys.base_prefix,sys.prefix,'/usr','/lib','/lib64','/proc','/sys','/dev','/etc')]
seen=set()
def guard(event,args):
    if event!='open' or isinstance(args[0],int): return
    p=Path(os.fsdecode(args[0])).resolve()
    write=bool(args[2] & (os.O_RDWR|os.O_WRONLY|os.O_CREAT|os.O_TRUNC))
    if p.is_relative_to(home):
        if p.suffix=='.gz' and not write:
            seen.add(p.relative_to(home).as_posix())
        return
    if not write and any(p.is_relative_to(r) for r in system): return
    raise PermissionError('File outside source-only replay workspace: '+str(p))
sys.addaudithook(guard)
try:
    open(sys.argv[1],'rb')
except PermissionError:
    pass
else:
    raise RuntimeError('Outside-workspace read guard inactive')
sys.argv=['train.py',*sys.argv[2:]]
runpy.run_path('train.py',run_name='__main__')
Path('gzip_opens.txt').write_text('\n'.join(sorted(seen))+'\n')
'''


def replay(year, a, scratch):
    wd=scratch/f'source_{year}'
    wd.mkdir()
    for n in ('features','labels','out'):
        (wd/n).mkdir()
    for y in (2022,2023):
        name=f'candidates_{y}.csv.gz'
        shutil.copy2(a.features/name,wd/'features'/name)
    name=f'truth_{year}.csv.gz'
    shutil.copy2(a.truth/name,wd/'labels'/name)
    assert list((wd/'labels').iterdir())==[wd/'labels'/name]
    shutil.copy2(a.ranker,wd/'train.py')
    shutil.copy2(a.protocol,wd/'PROTOCOL.md')
    (wd/'worker.py').write_text(WORKER)
    other_truth=a.truth/f'truth_{4045-year}.csv.gz'
    cmd=[sys.executable,'-I','worker.py',str(other_truth.resolve()),'--source',str(year),'--inputs','features','--truth',f'labels/{name}','--out','out','--protocol','PROTOCOL.md']
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    subprocess.run(cmd,cwd=wd,env=env,check=True)
    reads=(wd/'gzip_opens.txt').read_text().splitlines()
    assert [f for f in reads if f.startswith('labels/')]==[f'labels/{name}']
    assert sorted(f for f in reads if f.startswith('features/'))==['features/candidates_2022.csv.gz','features/candidates_2023.csv.gz']
    out=wd/'out'
    stats={}
    for item in (f'nominations_{year}.csv',f'scores_{year}.csv.gz',f'inner_{year}.csv',f'seal_{year}.json'):
        sha=digest(out/item)
        assert sha==digest(a.expected/item)
        stats[item]=sha
        shutil.copy2(out/item,scratch/'merged_inputs'/item)
    return dict(source=year,outside_outcome_read_blocked=True,labels_opened=[f for f in reads if f.startswith('labels/')],identical_worker_outputs=stats)


def check_repeats(a, scratch):
    sp=importlib.util.spec_from_file_location('listwise_trainer',a.ranker)
    module=importlib.util.module_from_spec(sp)
    sp.loader.exec_module(module)
    report=[]
    query_ids=set()
    for yr in (2022,2023):
        sel=pd.read_csv(a.features/f'candidates_{yr}.csv.gz',usecols=['pair_id'])
        query_ids.update(sel.pair_id.unique())
    for year in (2022,2023):
        file=f'candidates_{year}.csv.gz'
        base=pd.read_csv(a.features/file,float_precision='round_trip')
        assert not set(['rho1','rho2','strict','exact'])&set(base)
        true_base=module.load_input(a.features,year)
        original=pd.read_csv(a.original/f'features_{year}.csv.gz',float_precision='round_trip')
        registry=pd.read_csv(a.registry/f'base_train_{year}.csv.gz',usecols=['pair_id','group'])
        assert registry.pair_id.is_unique and set(registry.group)<=set(['train','development'])
        assert not query_ids.intersection(registry.pair_id)
        for rep in (1,2):
            mask=base.scope.eq('within')&base.input_rep.eq(rep)
            source=original[original.input_rep==rep]
            view=base[mask].merge(source,on=['input_rep','anchor_id','partner_id','pair_id'],how='left',validate='one_to_one',suffixes=('','_src'))
            assert view.full.equals(view.full_src) and view.single.equals(view.single_src)
            assert view.base_full1.equals(view.base_full2)
            # Replace every out-of-view feature by a sentinel. Keep only the keys for invoking the loader.
            masked=base.copy()
            numeric=['full','single','base_pred1','base_pred2','base_full1','base_full2','half1','half2']
            masked.loc[~mask,numeric]=12345678.9
            loc=scratch/f'mask_{year}_{rep}'
            loc.mkdir()
            masked.to_csv(loc/file,index=False,float_format='%.17g',compression={'method':'gzip','mtime':0})
            transformed=module.load_input(loc,year)
            def candidate_view(x):
                return module.panel(x[(x.scope=='within')&x.input_rep.eq(rep)]).sort_values(['anchor_id','partner_id']).reset_index(drop=True)
            own=candidate_view(true_base)
            sentinel=candidate_view(transformed)
            pd.testing.assert_frame_equal(own[module.ID+module.COLS],sentinel[module.ID+module.COLS],check_exact=True)
            report.append(dict(year=year,input_rep=rep,full_pool_rows=len(view),shortlist_rows=len(own),frozen_rank_features=len(module.COLS),input_scores_match_corresponding_query_repeat_exactly=True,model_features_unchanged_when_every_other_query_view_replaced=True,within_pair_scores_reference_one_query_repeat=True,base_training_pairs=len(registry),base_training_overlap_with_query_pairs=0))
    return report


def run(a):
    with tempfile.TemporaryDirectory(prefix='jipm_source_replay_') as td:
        temp=Path(td)
        (temp/'merged_inputs').mkdir()
        runs=[replay(y,a,temp) for y in (2022,2023)]
        subprocess.run([sys.executable,str(a.merge.resolve()),'--inputs',str(temp/'merged_inputs'),'--out',str(temp/'merged')],cwd=temp,check=True,capture_output=True)
        merged={}
        for n in ('candidate_scores.csv.gz','nominations.csv','seal.json'):
            sha=digest(temp/'merged'/n)
            assert sha==digest(a.original_merged/n)
            merged[n]=sha
        repeats=check_repeats(a,temp)
    result=dict(pass_all=True,worker_replays=runs,merged_identical_sha256=merged,within_input_audits=repeats,readout='Predictions and candidate scores only. Target-year outcome files were not opened by either source training worker; its own measurement year was supplied for fitting.')
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,indent=2)+'\n')
    print(a.out)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('features','truth','ranker','protocol','merge','expected','original-merged','original','registry','out'):
        p.add_argument('--'+name,required=True,type=Path)
    run(p.parse_args())
