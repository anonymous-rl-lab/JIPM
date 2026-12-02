"""Tune the bounded override veto on original development predictions and assess sealed rule."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd

MODES = ('cutoff_only','J_agrees','D_context_flip','J_or_D')
GRID = (0.05,0.1,0.2,0.3,0.5)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return pd.read_csv(path,float_precision='round_trip')


def signs(s):
    return np.where(abs(s)<=1e-8,0,np.sign(s)).astype(int)


def gate(aj,b,j,df,cutoff,mode):
    conflict=(signs(aj)*signs(b)==-1)
    original=conflict&(abs(aj)>=0.05)
    j_support=signs(j)==signs(aj)
    support={'cutoff_only': np.zeros(len(b),bool),'J_agrees':j_support,'D_context_flip':df,'J_or_D':j_support|df}[mode]
    ok=original&((abs(aj)>=cutoff)|support)
    return np.where(ok,signs(aj),signs(b))


def assess(y, b, original, pred):
    ref_good=b==y
    orig_good=original==y
    good=pred==y
    r0,h0=(~ref_good)&orig_good,ref_good&(~orig_good)
    r,h=(~ref_good)&good,ref_good&(~good)
    return {'n':len(y),'correct':int(good.sum()),'repairs_vs_B':int(r.sum()),'harms_vs_B':int(h.sum()),
            'old_repairs_retained':int((r&r0).sum()),'old_repairs_lost':int((r0&~r).sum()),
            'old_harms_prevented':int((h0&~h).sum()),'old_harms_retained':int((h0&h).sum()),
            'new_repairs':int((r&~r0).sum()),'new_harms':int((h&~h0).sum()),
            'net_correct_vs_old':int(good.sum()-orig_good.sum())}


def tune(root,out):
    out.mkdir(parents=True,exist_ok=True)
    files=['all_candidate_scores.npz','development_selection.json','development_AJ_fixed_alpha_probes.csv','training_AJ_fixed_alpha_probes.csv']
    dev=read(root/files[2])
    train=read(root/files[3])
    desc=json.loads((root/files[1]).read_text())
    assert desc['gate']['threshold']==.05
    with np.load(root/files[0],allow_pickle=False) as a:
        names=a['candidate_ids'].tolist()
        ds=a['development_scores']
        y,ids=a['development_truth'],a['development_ids']
        aj,b,j=[ds[:,names.index(desc['selected'][k]['descriptor']['candidate_id'])] for k in ('AJ','B_star','J')]
        assert len(set(a['training_ids'])&set(ids))==0
    assert np.allclose(aj,dev.d_actual,rtol=0,atol=1e-11) and len(set(ids))==len(ids)==600
    dguard=max(.05,.1*float(np.sqrt(np.mean(train.D_read_actual.to_numpy()**2))))
    dref=(dev.D_linear+dev.D_source_RBF+dev.D_product_mean_P).to_numpy()
    da=dev.D_read_actual.to_numpy()
    df=(abs(da)>=dguard)&(abs(dref)>=dguard)&(signs(da)*signs(dref)==-1)&(signs(da)==signs(aj))
    old=gate(aj,b,j,df,.05,'cutoff_only')
    scans=[]
    for tau in GRID:
        for mode in MODES:
            pred=gate(aj,b,j,df,tau,mode)
            z=assess(y,signs(b),old,pred)
            z.update(cutoff=tau,mode=mode,qualifies=(z['old_repairs_lost']==0 and z['old_harms_prevented']>0))
            scans.append(z)
    orig=assess(y,signs(b),old,old)
    assert orig['old_repairs_retained']==242 and orig['old_harms_retained']==15
    feasible=[z for z in scans if z['qualifies']]
    chosen=min(feasible,key=lambda z:(z['old_harms_retained'],z['cutoff'],MODES.index(z['mode']))) if feasible else scans[0]
    pd.DataFrame(scans).to_csv(out/'development_rules.csv',index=False)
    record={'qualifying_count':len(feasible),'candidates':len(scans),'development_rows':600,'baseline':orig,'chosen':chosen,
           'd_guard_from_train':dguard,'inputs':{f:sha(root/f) for f in files},'protocol_sha256':sha(Path(__file__).with_name('protocol.json')),
           'script_sha256':sha(Path(__file__)),'original_repair_ids_sha256':hashlib.sha256('\n'.join(sorted(ids[(signs(b)!=y)&(old==y)])).encode()).hexdigest(),
           'selection_status':'qualified' if feasible else 'fallback_original'}
    file=out/'decision_lock.json'
    file.write_text(json.dumps(record,indent=2)+'\n')
    (out/'decision_lock.sha256').write_text(sha(file)+'\n')


def evaluate(root,out):
    lock=out/'decision_lock.json'
    assert sha(lock)==(out/'decision_lock.sha256').read_text().strip()
    rec=json.loads(lock.read_text()); cfg=rec['chosen']
    assert rec['script_sha256']==sha(Path(__file__)) and rec['protocol_sha256']==sha(Path(__file__).with_name('protocol.json'))
    path=root/'confirmation_all_relation_predictions.csv'
    cols=['pair_id','control','seed','truth','score_AJ','score_B_star','score_J','guarded_D_read_background_flip','D_read_actual']
    q=read(path)[cols]
    q=q[q.control=='none'].copy()
    assert q.pair_id.is_unique and len(q)==3860
    aj,b,j,y=[q[n].to_numpy() for n in ('score_AJ','score_B_star','score_J','truth')]
    df=q.guarded_D_read_background_flip.to_numpy() & (signs(q.D_read_actual.to_numpy())==signs(aj))
    old=gate(aj,b,j,df,.05,'cutoff_only')
    candidate=gate(aj,b,j,df,cfg['cutoff'],cfg['mode'])
    bs=signs(b)
    preds={'B_star':bs,'original_gate':old,'development_chosen':candidate,'always_AJ':signs(aj),'always_J':signs(j)}
    rows=[]; byseed=[]; base=q[['pair_id','seed','truth']].copy()
    original=assess(y,bs,old,old)
    assert original['old_repairs_retained']==1803 and original['old_harms_retained']==46
    base['original_repair']=(bs!=y)&(old==y)
    base['original_harm']=(bs==y)&(old!=y)
    for name,pred in preds.items():
        z=assess(y,bs,old,pred);z['rule']=name;rows.append(z)
        base[name]=pred
        for seed in sorted(q.seed.unique()):
            m=q.seed==seed
            byseed.append(dict(seed=int(seed),rule=name,**assess(y[m],bs[m],old[m],pred[m])))
    pd.DataFrame(rows).to_csv(out/'confirmation_rules.csv',index=False)
    pd.DataFrame(byseed).to_csv(out/'confirmation_by_seed.csv',index=False)
    base.to_csv(out/'confirmation_ledger.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    (out/'verification.json').write_text(json.dumps({'confirmation_input_sha':sha(path),'decision_lock_sha':sha(lock),
        'confirmation_n':len(q),'selection_status':rec['selection_status'],'trained_rule':rows[2],
        'unique_ids':int(q.pair_id.nunique()),'seed_count':int(q.seed.nunique()),
        'both_exact_targets':bool(rows[2]['old_repairs_retained']==1803 and rows[2]['old_harms_retained']<46 and rows[2]['harms_vs_B']<46)},indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('select','evaluate'))
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    a=parser.parse_args()
    (tune if a.phase=='select' else evaluate)(a.source,a.out)
