"""Rebuild all score-only analyses from the bundled measurements and frozen model predictions."""
import argparse
from hashlib import sha256
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pandas as pd

BASE=Path(__file__).resolve().parent
SCI=BASE/'jipm_mining'

def sha(path):
    with path.open('rb') as stream:
        return sha256(stream.read()).hexdigest()

def run(script, *args, cwd=None):
    env=dict(os.environ)
    for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
        env[k]='1'
    subprocess.run([sys.executable,str(script),*map(str,args)],check=True,env=env,cwd=cwd)

def equal_tables(expected,actual):
    if expected.suffix=='.json':
        if json.loads(expected.read_text())!=json.loads(actual.read_text()):
            raise ValueError(f'JSON value mismatch: {actual}')
    else:
        left=pd.read_csv(expected,float_precision='round_trip')
        right=pd.read_csv(actual,float_precision='round_trip')
        pd.testing.assert_frame_equal(left,right,check_exact=False,rtol=1e-10,atol=1e-12)
    return str(expected.relative_to(SCI))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,default=BASE.parents[1]/'base',help='Shared native studies')
    p.add_argument('--correspondence',type=Path,default=BASE.parent/'correspondence',help='Parent-correspondence study roots')
    p.add_argument('--work',type=Path,required=True,help='Empty directory for score outputs')
    args=p.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent/'correspondence'))
    from materialize import restore_insights
    restore_insights()
    work=args.work.resolve()
    if work.exists() and any(work.iterdir()): raise SystemExit('Use an empty work directory.')
    work.mkdir(parents=True,exist_ok=True)
    atr=args.correspondence.resolve()/'atr'
    parpi=args.correspondence.resolve()/'parpi'
    atarget=atr/'evidence/all_targets_FOR_SCORING.csv'
    pledger=parpi/'observed/results/pair_ledger.csv.gz'
    a=SCI/'crossed_atr/out/predictions.csv.gz'
    p=SCI/'crossed_parpi/predictions.csv.gz'
    if sha(a)!=json.loads((a.parent/'SEAL.json').read_text())['prediction_sha256']:
        raise ValueError('ATR inference seal differs')
    if sha(p)!=json.loads((p.parent/'receipt.json').read_text())['sha256']:
        raise ValueError('PARPi inference seal differs')
    for nm in ('correspondence','benefit','fong','response'):
        (work/nm).mkdir()
    run(SCI/'correspondence/score.py','--atr',a,'--atr-targets',atarget,'--parpi',p,
        '--parpi-ledger',pledger,'--output',work/'correspondence/results.csv')
    checks=[equal_tables(SCI/'correspondence/results.csv',work/'correspondence/results.csv')]
    for fname in ('repeat_benefit.py','residual_direction.py','historical_control.py'):
        out=work/'benefit'
        if fname=='historical_control.py': out=out/'historical_controls.csv'
        run(SCI/'benefit'/fname,pledger,out)
    for fname in ('project_errors.py','reweight.py'):
        run(SCI/'response'/fname,'--atr-root',atr,'--parpi-root',parpi,'--out',work/'response')
    run(SCI/'fong/audit_factors.py','--study',args.base.resolve()/'trio/fong','--out',work/'fong')
    # This released analysis places output next to its code; isolate that regenerated output.
    shutil.copytree(SCI/'jonikas/inputs',work/'jonikas/inputs')
    shutil.copyfile(SCI/'jonikas/exact_layout.py',work/'jonikas/exact_layout.py')
    run(work/'jonikas/exact_layout.py')
    for nm in ('fong','benefit','response'):
        for file in sorted((SCI/nm/'results').iterdir()):
            checks.append(equal_tables(file,work/nm/file.name))
    for file in sorted((SCI/'jonikas').glob('*.csv')):
        checks.append(equal_tables(file,work/'jonikas'/file.name))
    for path, expected in json.loads((SCI/'regenerated_tables.json').read_text()).items():
        group, _, name = Path(path).parts
        f = work/group/name
        raw = gzip.decompress(f.read_bytes()) if f.suffix=='.gz' else f.read_bytes()
        if sha256(raw).hexdigest()!=expected:
            raise ValueError(f'Regenerated table hash differs: {path}')
        checks.append(path)
    (work/'score_verification.json').write_text(json.dumps({'checks':len(checks),'files':checks,'status':'pass'},indent=2))
    print(f'Reproduced {len(checks)} archived score outputs.',flush=True)

if __name__=='__main__':
    main()
