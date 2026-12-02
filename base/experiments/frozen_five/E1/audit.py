"""Independently extract held-out decisions and compare them to the frozen original release."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd
from scipy.special import ndtr
from sklearn.metrics import roc_auc_score


def table(path):
    return pd.read_csv(path, float_precision='round_trip')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def run(root, out):
    source = root/'reference/mechanism'
    dst = out/'deliver'
    dst.mkdir(parents=True,exist_ok=True)
    conf = read_json(root/'configs/mechanism.json')
    original = table(source/'formal_summary.csv').set_index(['scenario','seed','level','family'])
    b1_compare = read_json(out/'sim/formal_B1/formal_B1_checks.json')
    assert len(b1_compare)==9
    delta = max(max(r['max_abs_difference'].values()) for r in b1_compare)
    families = ('joint','A_match','A_rbf','full_P_RBF')
    oracle = {}
    fits, changes, block_digests = [], [], {}
    correction = math.sqrt(math.log(2*conf['certification_M_reserved']/conf['family_alpha'])/
                           (2*conf['independent_test_n']))
    for c in conf['scenarios']:
        condition = c['id']
        a,b,rho = (c[k] for k in ('a','b','rho'))
        p = ndtr(-abs(a))
        joint = ndtr(-math.sqrt((a*a+b*b-2*rho*a*b)/(1-rho*rho)))
        oracle[condition] = {'p_bayes':p,'joint_bayes':joint,'additive_risk_floor':(p+joint)/2,
                             'p_to_joint_reduction':p-joint}
        for seed in conf['seeds']:
            levels = ('ideal','noise1','noise2') if condition in conf['noise_scenarios'] else ('ideal',)
            for level in levels:
                key=f'{condition}_seed{seed}_{level}'
                branch = out/'sim/formal_B1' if condition=='B1' else out/'extra'
                orig = source/'formal'/key
                folder = branch/'mechanism/formal'/key
                file = folder/'test_predictions.csv'
                q=table(file)
                assert len(q)==4096 and q.instance_id.is_unique
                refcells=read_json(orig/'result.json')
                candidate=read_json(folder/'result.json')
                for fit,ref_fit in zip(candidate['choices'],refcells['choices'],strict=True):
                    assert {k:v for k,v in fit.items() if k!='seconds'}=={k:v for k,v in ref_fit.items() if k!='seconds'},key
                for label in ('train_audit','test_audit','ledger','results',
                              'ideal_B2_equivalence','hidden_parameters_used_for_learning'):
                    assert candidate[label] == refcells[label],(key,label)
                assert candidate['train_audit']['stream']!=candidate['test_audit']['stream']
                raw=file.read_bytes()
                digest=sha(raw)
                dct={'rerun_native_csv_sha256':digest}
                if condition=='B1':
                    with gzip.open(orig/'test_predictions.csv.gz','rb') as f:
                        dct['reference_decoded_sha256']=sha(f.read())
                    assert digest == dct['reference_decoded_sha256']
                block_digests[key]=dct
                wrongs={}
                for fam in families:
                    d=(q[fam+'_score']-q[fam+'_reverse'])/2
                    error=(d>=0)!=(q.Y>0)
                    assert np.array_equal(error,q[fam+'_wrong'])
                    wrongs[fam]=error
                    ref=original.loc[(condition,seed,level,fam)]
                    n=int(error.sum())
                    assert n==ref.errors
                    # Published AUROC uses the forward score and the original binary labels.
                    auc=roc_auc_score(q.Y>0,q[fam+'_score'])
                    assert abs(auc-ref.auroc)<1e-13
                    fits.append({'scenario':condition,'seed':seed,'level':level,'family':fam,'n':len(q),
                                 'errors':n,'accuracy':1-n/len(q),'auc':auc,'v43_errors':int(ref.errors),
                                 'joint_B1_certified_upper':n/len(q)+correction if fam=='joint' and condition=='B1' else None})
                changes.append({'scenario':condition,'seed':seed,'level':level,'n':len(q),
                                'joint_fixes_vs_matched_additive':int((wrongs['A_match']&~wrongs['joint']).sum()),
                                'joint_losses_vs_matched_additive':int((~wrongs['A_match']&wrongs['joint']).sum())})
    pd.DataFrame(oracle).T.rename_axis('scenario').to_csv(dst/'population_risks.csv')
    pd.DataFrame(fits).to_csv(dst/'formal_models.csv',index=False)
    pd.DataFrame(changes).to_csv(dst/'paired_changes.csv',index=False)
    with (dst/'directions.csv.gz').open('wb') as raw_out:
        with gzip.GzipFile(fileobj=raw_out, mode='wb',mtime=0,filename='') as writer:
            writer.write(b'scenario,seed,level,instance_id,y,joint,A_match,A_rbf,full_P_RBF\n')
            for r in changes:
                condition,seed,level=(r[c] for c in ('scenario','seed','level'))
                folder=out/('sim/formal_B1' if condition=='B1' else 'extra')/'mechanism/formal'/f'{condition}_seed{seed}_{level}'
                q=table(folder/'test_predictions.csv')
                coded=pd.DataFrame({'scenario':condition,'seed':seed,'level':level,'instance_id':q.instance_id,'y':q.Y})
                for fam in families:
                    coded[fam]=np.where(q[fam+'_score']>=q[fam+'_reverse'],1,-1)
                writer.write(coded.to_csv(index=False,header=False).encode())
    cal=out/'calibration/mechanism/calibration'
    original_cal=source/'calibration'
    a,b=read_json(cal/'result.json'),read_json(original_cal/'result.json')
    for k in a:
        if k!='seconds':
            assert a[k]==b[k],k
    shutil.copyfile(cal/'scale_error_guarantee.csv',dst/'calibration.csv')
    dplus=[]
    expected_dplus=table(root/'studies/gb37/figures/plot_data/fig1c_interface_ablation.csv')
    for seed in conf['seeds']:
        folder=out/'sim'/f'interface_{seed}'
        q=table(folder/'predictions.csv.gz')
        res=read_json(folder/'result.json')
        assert len(q)==4096 and q.instance_id.is_unique
        for fam in ('D_A_match','D_joint','Dplus_A_match','Dplus_joint'):
            err=int(((q[fam]>=0)!=(q.Y>0)).sum())
            assert err==res['errors'][fam]
            dplus.append({'seed':seed,'model':fam,'wrong':err,'n':len(q)})
        a=expected_dplus[expected_dplus.seed==seed].iloc[0]
        assert res['errors']['D_A_match']==a.errors_D and res['errors']['Dplus_A_match']==a.errors_D_plus
        shutil.copyfile(folder/'predictions.csv.gz',dst/f'Dplus_seed{seed}_reconstructed_predictions.csv.gz')
    pd.DataFrame(dplus).to_csv(dst/'Dplus_error_counts.csv',index=False)
    assert len(fits)==120 and len(changes)==30
    assert abs(oracle['B2']['p_to_joint_reduction'])==abs(oracle['B4']['p_to_joint_reduction'])==0
    upper=max(v['joint_B1_certified_upper'] for v in fits if v['joint_B1_certified_upper'] is not None)
    report={'status':'PASS','conditions':len(oracle),'blocks':len(changes),'formal_fits':len(fits),
            'formal_test_rows':sum(r['n'] for r in changes),'formal_training_rows':len(changes)*512,
            'family_size':conf['certification_M_reserved'],'alpha':conf['family_alpha'],
            'B1_rows':9*4096,'B1_all_decompressed_original_csv_bytes_exact':True,
            'B1_max_abs_score_difference':delta,'B1_worst_risk_upper_bound':upper,
            'B1_additive_floor':oracle['B1']['additive_risk_floor'],
            'B1_min_certification_gap_pp':100*(oracle['B1']['additive_risk_floor']-upper),
            'all_120_original_cell_metrics_exact':True,
            'all_30_train_test_streams_and_fit_selections_match_reference':True,
            'B1_to_B6_reference_mode':'B1 original predictions available; B2-B6 original per-block metrics and selections.',
            'Dplus_source':'Published implementation reconstructing original generator and inputs. Original historical per-instance comparator unavailable.',
            'Dplus_aggregate_additive_D':sum(r['wrong'] for r in dplus if r['model']=='D_A_match'),
            'Dplus_aggregate_additive_expanded':sum(r['wrong'] for r in dplus if r['model']=='Dplus_A_match'),
            'Dplus_test_rows':3*4096,'calibration_levels':b['levels'],
            'noise_calibration_recomputed':True}
    (dst/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    (dst/'predictions_sha256.json').write_text(json.dumps(block_digests,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--engine',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args();run(args.engine.resolve(),args.out.resolve())
