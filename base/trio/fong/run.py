"""Refit and verify PaD Fong 1.0 and its three study comparators offline."""
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
import argparse
import gzip
import json
import lzma
import os
import shutil
import subprocess
import sys

for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
KEYS = ['gene_a','gene_b','source','target']
ENDS = ['Gal15','Anti15']
COMPARATORS = ['tm_legacy_simple','tm_legacy_add','end_all_best']


def check(ok, error):
    if not ok:
        raise ValueError(error)


def expand(file, destination, metadata):
    rows = lzma.decompress((HERE/'data'/(file+'.xz')).read_bytes()).decode('ascii').splitlines()
    header, columns = rows[0], [r.split('|') for r in rows[1:]]
    check(all(len(c)==metadata[file]['rows'] for c in columns),file+' column length')
    csv = ('\n'.join([header,*(','.join(r) for r in zip(*columns))])+'\n').encode('ascii')
    check(sha256(csv).hexdigest()==metadata[file]['sha256_csv'],file+' restored-byte checksum')
    (destination/file).write_bytes(gzip.compress(csv,mtime=0) if file.endswith('.gz') else csv)


def sub(script, *args):
    subprocess.run([sys.executable,'-B',str(script),*map(str,args)],check=True)


def run(root, output):
    """Run with the bundled inputs; root is accepted for the common release API."""
    out = Path(output).resolve()
    out.mkdir(parents=True,exist_ok=True)
    expected = json.loads((HERE/'reference/reference.json').read_text())
    for name, expected_digest in expected['state'].items():
        check(sha256((HERE/'model'/name).read_bytes()).hexdigest()==expected_digest, name+' frozen checksum')
    with TemporaryDirectory(prefix='fong-fit-') as tmp:
        work = Path(tmp)
        train = work/'source/fong2024'
        train.mkdir(parents=True)
        for name in ('early.csv.gz','late_train.csv.gz','folds.csv'):
            expand(name,train,expected)
        for name in ('metadata.json','rna.npz'):
            shutil.copyfile(HERE/'data'/name,train/name)
        state = work/'trained'
        sub(HERE/'model/freeze.py',train,'--out',state)
        check((state/'index.json').read_bytes()==(HERE/'model/index.json').read_bytes(),'refit lookup tables differ')
        with np.load(state/'coefficients.npz',allow_pickle=False) as fit, np.load(HERE/'model/coefficients.npz',allow_pickle=False) as frozen:
            check(set(fit.files)==set(frozen.files),'fitted state columns')
            for k in fit.files:
                check(fit[k].shape==frozen[k].shape and fit[k].tobytes()==frozen[k].tobytes(),'coefficient mismatch '+k)
        early_only = work/'prediction'
        early_only.mkdir()
        shutil.copyfile(train/'early.csv.gz',early_only/'early.csv.gz')
        sub(HERE/'model/predict.py',early_only/'early.csv.gz',early_only/'all.csv','--state-dir',state)
        pred = pd.read_csv(early_only/'all.csv')
        folds = pd.read_csv(train/'folds.csv')
        pred = pred.merge(folds,on=KEYS[:2],validate='many_to_one')
        pred = pred[pred.fold<2].sort_values(['fold',*KEYS])
        counts = {}
        for fold,rows in pred.groupby('fold',sort=True):
            ref = expected['fold_predictions'][str(fold)]
            check(sha256(rows[KEYS].to_csv(index=False).encode()).hexdigest()==ref['keys'],'prediction identity')
            for end in ENDS:
                arr = np.ascontiguousarray(rows[end],dtype='<f8')
                check(sha256(arr.tobytes()).hexdigest()==ref[end],f'fold {fold}: {end} differs')
            counts[str(fold)] = len(rows)*len(ENDS)
        check(sum(counts.values())==18184,'expected 18184 margins')
        pred.to_csv(out/'fong_margins.csv.gz',index=False,compression={'method':'gzip','mtime':0})
        # Comparator fitting and prediction also finish before opening any evaluation targets.
        sub(HERE/'refit_controls.py',train,work/'controls.csv')
        baselines = pd.read_csv(work/'controls.csv')
        for name in COMPARATORS:
            b = baselines[baselines.model==name].sort_values(KEYS)
            check(b[KEYS].reset_index(drop=True).equals(pred[pred.fold==0][KEYS].reset_index(drop=True)),name+' identities')
            signs = np.ascontiguousarray(np.sign(b[ENDS]),dtype='int8')
            check(sha256(signs.tobytes()).hexdigest()==expected['fold_predictions']['controls'][name],name+' predictions')
        joined = pd.concat([pred[pred.fold==0].assign(model='vr_primary'),baselines],ignore_index=True)
        joined = joined[KEYS+['model',*ENDS]].sort_values(['model',*KEYS])
        sealed = train/'out'
        sealed.mkdir()
        predictions = sealed/'confirm_predictions.csv.gz'
        joined.to_csv(predictions,index=False,compression={'method':'gzip','mtime':0})
        (sealed/'confirm_seal.json').write_text(json.dumps({'prediction_sha256':sha256(predictions.read_bytes()).hexdigest()}))
        expand('late_reserve.csv.gz',train,expected)
        # The original scorer controls the nearest-parent convention and clustered intervals.
        command = ['--study','fong2024','--data',train.parent,'--out',out,'--ledger','all']
        for name in COMPARATORS:
            command.extend(['--contrast','vr_primary:'+name])
        sub(HERE/'score.py',*command)
        # Keep the scoring receipt portable after deleting the temporary source tree.
        receipt_file = out/'receipt.json'
        receipt = json.loads(receipt_file.read_text())
        entry = receipt['fong2024']
        entry['truth_file'] = 'fong2024/late_reserve.csv.gz'
        for record in entry['predictions']:
            record['path'] = 'fong2024/out/confirm_predictions.csv.gz'
        receipt_file.write_text(json.dumps(receipt,indent=2)+'\n')
    for name in ('scorecard.csv','cycles.csv'):
        observed = pd.read_csv(out/name)
        # Fong 1.0 exported the selected rows after one pandas CSV import.
        observed.to_csv(out/name,index=False)
        check((out/name).read_bytes()==(HERE/'reference'/name).read_bytes(),name+' differs from frozen export')
    all_relations = pd.read_csv(out/'relations.csv.gz')
    changes = all_relations[all_relations.stratum.eq('switch') & all_relations.change.isin(['repaired','broken'])]
    archived = pd.read_csv(HERE/'reference/switch_changes.csv')
    sort_cols = ['reference','gene_a','gene_b']
    pd.testing.assert_frame_equal(changes.sort_values(sort_cols).reset_index(drop=True),
                                  archived[changes.columns].sort_values(sort_cols).reset_index(drop=True),
                                  check_exact=True)
    changes.to_csv(out/'switch_changes.csv',index=False)
    # The per-comparator table has already matched the archived scorecard byte for byte.
    # Report the recomputed totals and discordant strict-switch calls for each comparison.
    scorecard = pd.read_csv(out/'scorecard.csv').set_index('reference', verify_integrity=True)
    primary = scorecard.loc['tm_legacy_simple']
    switch_comparisons = {
        name: {'reference_correct': int(row.switch_reference_correct),
               'candidate_only': int(row.switch_repaired), 'reference_only': int(row.switch_broken)}
        for name, row in scorecard.iterrows()
    }
    verify = {'status':'PASS','fold_endpoint_margins':counts,'exact_endpoint_margins':sum(counts.values()),
              'fitted_fields_verified':True,
              'strict_switch':[int(primary.switch_candidate_correct),int(primary.switch_n)],
              'strict_stable':[int(primary.stable_candidate_correct),int(primary.stable_n)],
              'all_records':[int(primary.overall_candidate_correct),int(primary.overall_n)],
              'strict_switch_comparisons':switch_comparisons,
              'scorecard_rows':len(scorecard),'comparator_sign_rows':len(baselines),
              'strict_switch_change_records':len(changes),'relationships_in_ledger':len(all_relations)//len(COMPARATORS)}
    (out/'verification.json').write_text(json.dumps(verify,indent=2)+'\n')
    print(json.dumps(verify),flush=True)
    return verify


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    run(None,parser.parse_args().output)
