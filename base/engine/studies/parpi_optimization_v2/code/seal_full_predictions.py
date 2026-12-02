#!/usr/bin/env python3
"""Seal all completed full predictions and the prespecified scorer before scoring."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib,json

ROOT=Path(__file__).resolve().parents[1]
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def main():
    out=ROOT/'protocol/full_predictions_sealed.json'
    if out.exists():raise SystemExit('Prediction seal already exists; preserve it.')
    fp=ROOT/'protocol/algorithm_freeze.json';freeze=json.loads(fp.read_text())
    assert freeze['status']=='FROZEN_AFTER_TARGET_SMOKE'
    files={str(fp.relative_to(ROOT)):sha(fp)};models={};summaries={}
    for year in [2023,2022]:
        for rep in [1,2]:
            job=f'{year}_D{rep}_Y{3-rep}';directory=ROOT/'results/frozen_full'/job
            done=json.loads((directory/'completion.json').read_text())
            manifest=json.loads((directory/'input_manifest.json').read_text())
            assert done['status']=='COMPLETE' and done['stage']=='full' and done['fits']==21
            assert done['seeds']==freeze['landmark_seeds']
            assert set(done['models'])==set(freeze['full_protocol']['models'])
            assert not done['test_targets_loaded'] and not manifest['test_targets_loaded']
            assert manifest['algorithm_freeze_sha256']==sha(fp)
            assert manifest['code_sha256']==freeze['scientific_code_sha256']
            assert sha(directory/'input_manifest.json')==done['input_manifest_sha256']
            assert sha(directory/'predictions_mean.csv')==done['predictions_sha256']
            for p in sorted(directory.rglob('*')):
                if p.is_file() and '__pycache__' not in p.parts:files[str(p.relative_to(ROOT))]=sha(p)
            models[job]=done['models'];summaries[job]=done
    for name in ['score_frozen_v2.py','scoring_spec_v2.json','scoring_self_test_v2.json']:
        p=ROOT/'agents/structured_ridge'/name;assert p.exists(),str(p)
        files[str(p.relative_to(ROOT))]=sha(p)
    record={'status':'frozen','sealed_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
            'algorithm_freeze_sha256':sha(fp),'models_by_job':models,'landmark_seeds':freeze['landmark_seeds'],
            'files':files,'summaries':summaries,'test_targets_loaded_during_prediction':False,
            'scoring_authorized':'After this seal, evaluate the original historical holdout without changing the frozen model.'}
    with out.open('x') as f:f.write(json.dumps(record,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    (ROOT/'protocol/full_predictions_sealed.sha256').write_text(sha(out)+'  full_predictions_sealed.json\n')
    print(json.dumps({'seal_sha256':sha(out),'files':len(files),'jobs':len(models)}))

if __name__=='__main__':main()
