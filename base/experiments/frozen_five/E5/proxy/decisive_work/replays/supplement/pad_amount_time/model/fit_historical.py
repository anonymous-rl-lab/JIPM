"""Reuse the PaD Hsp12 orientation kernels and their historical fold-specific ridge heads."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

for env in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[env]='1'

import numpy as np
import pandas as pd
from scipy.linalg import solve

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'archive'))
import fit as matched


KEY = ['a','b']
TASKS = ['rate','duration']
RIDGE = .3


def raw_clock(a,b,z):
    """Nine archived orientation features, after dividing all three values by one training-only unit."""
    qa,qb = abs(z-a),abs(z-b)
    return np.column_stack([a-b, a*a-b*b, (a-b)/(abs(a)+abs(b)+.1), qa-qb,
                            np.logaddexp(0.,qa)-np.logaddexp(0.,qb),abs(a-b),
                            (a+b)/2,z,np.minimum(qa,qb)])


def orient(raw,scale):
    canonical = np.tanh(raw/scale)
    reversed_order = canonical.copy()
    reversed_order[:,:5] *= -1
    return canonical,reversed_order


def clock_map(anchors,colors):
    x = colors.loc[anchors.index].to_numpy()
    y = anchors.to_numpy()
    dx = x-x.mean()
    slope = max(0.,dx@(y-y.mean())/(dx@dx))
    offset = y.mean()-slope*x.mean()
    return offset+slope*colors,offset,slope


def kernels(x,xrev,x_train,p,pr,p_train,t,t_train):
    kd = matched.archived.rbf(x,x_train)
    kdr = matched.archived.rbf(xrev,x_train)
    kp = matched.archived.rbf(p,p_train)
    kpr = matched.archived.rbf(pr,p_train)
    kt = matched.archived.rbf(t,t_train)
    return {'J':(kd*kp*kt-kdr*kpr*kt)/2, 'A':(.5*(kp+kd)*kt-.5*(kpr+kdr)*kt)/2}


def weights(train_kernels,y):
    return {name:solve(mat+len(y)*RIDGE*np.eye(len(y)),y,assume_a='pos',check_finite=False)
            for name,mat in train_kernels.items()}


def main(data,measure,out):
    out.mkdir(exist_ok=True,parents=True)
    rows,p,pr,t = matched.load_inputs(data)
    singles = pd.read_csv(data/'single_inputs.csv').set_index('symbol')
    measured = pd.read_csv(measure, usecols=KEY + ['a_symbol','b_symbol','rate_true','duration','rate_proxy'])
    frame = rows.merge(measured,on=KEY,how='left',validate='many_to_one',sort=False)
    assert frame[['rate_true','duration','rate_proxy']].notna().all().all()
    held = rows.groupby(KEY,sort=True).indices
    folds, scales = [], []
    records = []
    y = rows.y.to_numpy()
    for (a,b),positions in held.items():
        if len(positions)!=2:
            continue
        train = np.flatnonzero(~(rows.a.isin([a,b]) | rows.b.isin([a,b])).to_numpy())
        test = rows.iloc[positions].reset_index().set_index('task').loc[TASKS,'index'].to_numpy()
        test_symbols = frame.loc[test[0],['a_symbol','b_symbol']].tolist()
        assert not set(test_symbols)&(set(frame.a_symbol.iloc[train])|set(frame.b_symbol.iloc[train]))
        train_symbols = sorted(set(frame.a_symbol.iloc[train])|set(frame.b_symbol.iloc[train]))
        sample = rows.iloc[train]
        sizes = sample.groupby(KEY).size()
        fold = dict(a=a,b=b,train_rows=len(train),train_pairs=len(sizes),
                    train_dual=int((sizes==2).sum()),train_genes=len(train_symbols))
        old, old_rev,old_unit,old_scale = matched.archived.d_adapter(rows,train)
        fold['legacy_single_unit'] = old_unit
        old_check = raw_clock(frame.s_a.to_numpy()/old_unit,frame.s_b.to_numpy()/old_unit,frame.d.to_numpy()/old_unit)
        np.testing.assert_allclose(orient(old_check,old_scale)[0],old,atol=1e-14,rtol=0)
        direct = np.empty_like(old)
        quotient = np.empty_like(old)
        task_scales = np.empty_like(old)
        for q in TASKS:
            single = singles[q+'_anchor'].drop(index=test_symbols,errors='ignore').dropna()
            mapping,intercept,slope = clock_map(single,singles[q+'_color'])
            fold.update({'n_anchors':len(single),q+'_clock_slope':slope,q+'_clock_intercept':intercept})
            selection = frame.task.eq(q).to_numpy()
            unit = mapping.loc[train_symbols].median()
            fold[q+'_unit'] = unit
            fold[q+'_A'],fold[q+'_B'] = mapping[test_symbols].tolist()
            x_a = frame.a_symbol[selection].map(mapping).to_numpy()/unit
            x_b = frame.b_symbol[selection].map(mapping).to_numpy()/unit
            z = frame.loc[selection,'rate_true' if q=='rate' else 'duration'].to_numpy()/unit
            derived_z = frame.loc[selection,'rate_proxy'].to_numpy()/unit if q=='rate' else z
            direct[selection] = raw_clock(x_a,x_b,z)
            quotient[selection] = raw_clock(x_a,x_b,derived_z)
            scale = np.sqrt(np.mean(direct[train[selection[train]]]**2,axis=0))
            scale[scale<1e-8] = 1.
            task_scales[selection] = scale
            scales.append(dict(a=a,b=b,task=q,**{f'physical_rms_{k}':v for k,v in enumerate(scale)},
                               **{f'old_rms_{k}':v for k,v in enumerate(old_scale)}))
        assert np.array_equal(direct[test[1]],quotient[test[1]])
        folds.append(fold)
        physical,physical_rev = orient(direct,task_scales)
        for domain,train_d,train_dr,scale in [('frozen',old,old_rev,old_scale),
                                              ('physical',physical,physical_rev,task_scales)]:
            train_kernels = matched.projected_kernels(train_d,train_dr,p,pr,t,train,train)
            trained = weights(train_kernels,y[train])
            candidates = {'direct':orient(direct,scale),'quotient':orient(quotient,scale)}
            if domain=='frozen':
                candidates['legacy'] = (old,old_rev)
            query = {}
            for kind,(xx,xxr) in candidates.items():
                v = kernels(xx[test],xxr[test],train_d[train],p[test],pr[test],p[train],t[test],t[train])
                for arm,w in trained.items():
                    scores = v[arm]@w
                    query[(arm,kind)] = scores
                    method = arm+'_legacy' if kind=='legacy' else arm+'_'+domain+'_'+kind
                    records.append(dict(a=a,b=b,method=method,rate_score=scores[0],duration_score=scores[1]))
            for arm in trained:
                np.testing.assert_allclose(query[arm,'direct'][1],query[arm,'quotient'][1],rtol=0,atol=1.e-15)
    scores = pd.DataFrame(records)
    assert len(scores)==144*10 and not scores.duplicated(KEY+['method']).any()
    ref = pd.read_csv(data/'legacy_reference.csv',float_precision='round_trip')
    ref['method'] = ref.model+'_legacy'
    q = ref.merge(scores,on=KEY+['method'],suffixes=('_archived','_now'),validate='one_to_one')
    assert len(q)==288
    diffs = []
    for s in ['rate','duration']:
        diffs.extend(np.abs(q[s+'_score_archived']-q[s+'_score_now']))
    err = max(diffs)
    assert err < 1e-11
    scores.to_csv(out/'scores.csv',index=False,float_format='%.17g')
    pd.DataFrame(folds).to_csv(out/'folds.csv',index=False)
    pd.DataFrame(scales).to_csv(out/'rms.csv',index=False)
    (out/'audit.json').write_text(json.dumps(dict(queries=144,n_methods=10,
        archive_max_abs_score_deviation=err,ridge=RIDGE,
        measured_inputs_sha256=hashlib.sha256(measure.read_bytes()).hexdigest()),indent=2)+'\n')
    print('PASS',len(q),'historical score pairs; worst absolute deviation',err)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=ROOT/'data')
    parser.add_argument('--measurement',type=Path,default=ROOT.parent/'measurement/results/pairs.csv')
    parser.add_argument('--out',type=Path,default=ROOT/'results')
    opt = parser.parse_args()
    main(opt.data,opt.measurement,opt.out)
