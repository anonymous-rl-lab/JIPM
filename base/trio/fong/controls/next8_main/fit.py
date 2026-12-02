"""Condition glucose responses on a partner's repeated response and external RNA."""
import os
for thread_key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[thread_key] = '1'

from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'next7_debug'))
from factorized import COLUMNS, CONDS, EXP, KEY, tables

MODELS = ('sr_anchor', 'sr_partner', 'sr_rna', 'sr_full')
PENALTIES = np.array([0.01, 0.1, 1., 10., 100.])


def scaled(block, train):
    """Constant columns occur when the number of genes is small."""
    avg = block[train].mean(axis=0)
    sd = block[train].std(axis=0)
    return (block - avg) / np.where(sd > 1e-8, sd, 1.)


def designs(rows, rna, train):
    a, b, pair = (rows['Glc15_' + c].to_numpy() for c in ('a', 'b', 'ab'))
    ga, gb = (rows[c].to_numpy(dtype=int) for c in ('rna_a', 'rna_b'))
    seen = np.unique(np.r_[ga[train], gb[train]])
    id_a = (ga[:, None] == seen).astype(float)
    id_b = (gb[:, None] == seen).astype(float)
    singles = np.r_[a[train], b[train]]
    avg, std = singles.mean(), max(singles.std(), 1e-8)
    a_z, b_z = (a - avg) / std, (b - avg) / std
    mid = (a + b) / 2 - pair
    phen = np.column_stack(((a + b) / 2, np.abs(a - b), pair, mid, pair - a - b))
    knots = np.quantile(phen[train], [.25, .5, .75], axis=0)
    spline = np.column_stack([phen] + [np.maximum(phen - k, 0) for k in knots])
    spline = scaled(spline, train) / np.sqrt(spline.shape[1])
    x = rna['X'].astype(float)
    x = x[:, np.isfinite(x[seen]).any(0)]
    med = np.nanmedian(np.where(np.isfinite(x[seen]), x[seen], np.nan), axis=0)
    x = np.where(np.isfinite(x), x, med)
    pc = PCA(svd_solver='full', n_components=min(8, len(seen)-1)).fit(x[seen])
    proj = pc.transform(x) / np.sqrt(np.maximum(pc.explained_variance_, 1e-8))
    ra, rb = proj[ga], proj[gb]
    gene_main = np.column_stack(((ra + rb) / 2, ra * rb, np.abs(ra - rb)))
    gene_main = scaled(gene_main, train) / np.sqrt(gene_main.shape[1])
    v_z = scaled(mid[:, None], train)
    # Interactions respect exchange symmetry. Center without dividing sparse
    # identity columns by their prevalence, so rare parents shrink naturally.
    role = np.column_stack((id_a*b_z[:, None] + id_b*a_z[:, None], (id_a+id_b)*v_z))
    conditional = np.column_stack((ra*b_z[:, None] + rb*a_z[:, None], (ra+rb)*v_z))
    conditional = scaled(conditional, train)/np.sqrt(conditional.shape[1])
    base = np.column_stack((spline, gene_main, id_a + id_b))
    odd = np.column_stack(((b_z-a_z), id_b - id_a))
    return odd, dict(sr_anchor=base, sr_partner=np.c_[base,role],
                     sr_rna=np.c_[base,conditional], sr_full=np.c_[base,role,conditional])


def path(X, y, train, query, center):
    x0 = X[train].mean(0) if center else 0.
    y0 = y[train].mean(0) if center else 0.
    z = X[train] - x0
    ev, vec = eigh(z.T @ z, check_finite=False)
    cov = vec.T @ (z.T @ (y[train] - y0))
    basis = (X[query] - x0) @ vec
    return np.stack([(basis @ (cov / (np.maximum(ev,0)[:,None]+lam)))+y0 for lam in PENALTIES], axis=2)


def fit_one(rows, rna, study, source, target):
    training = np.flatnonzero(rows.fold.ge(3))
    val = np.flatnonzero(rows.fold.eq(2))
    refit = np.flatnonzero(rows.fold.ge(2))
    query = np.flatnonzero(rows.fold.lt(2))
    y = rows[COLUMNS].to_numpy()
    assert np.isnan(y[query]).all() and np.isfinite(y[refit]).all()
    scores, traces = {}, []
    for full in [False,True]:
        tr, te = (refit,query) if full else (training,val)
        odd, designs_by_model = designs(rows,rna,tr)
        for model, des in [('order',odd),*designs_by_model.items()]:
            yy = y[:,::2] if model=='order' else y[:,1::2]
            predictions = path(des, yy, tr, te, model!='order')
            if not full:
                mse = np.mean((predictions - yy[te,:,None])**2,axis=0)
                scores[model] = mse.argmin(1)
                for k,end in enumerate(CONDS):
                    for c, lam in enumerate(PENALTIES):
                        traces.append((study,source,model,end,lam,mse[k,c],c==scores[model][k]))
            else:
                scores[model] = predictions[:,np.arange(2),scores[model]]
    out = []
    for model in MODELS:
        d = rows.iloc[query][KEY+['fold']].copy()
        d['study'],d['source'],d['target'],d['model'] = study,source,target,model
        for c,end in enumerate(CONDS):
            d[end+'_order'] = scores['order'][:,c]
            d[end+'_midpoint'] = scores[model][:,c]
            d[end] = scores['order'][:,c]*scores[model][:,c]
        out.append(d)
    return pd.concat(out), traces


def fit(dest):
    exports, trace = [], []
    for study in EXP:
        data, rna, _, refs = tables(study,ROOT/'next6_ddr')
        cov = KEY+['batch','fold','rna_a','rna_b','Glc15_a','Glc15_b','Glc15_ab']
        primary = data.ref.eq(refs[0])
        inputs = data.loc[primary,cov]
        labels = data.loc[primary & data.fold.ge(2), KEY+['batch']+COLUMNS]
        for s,t in EXP[study][-1]:
            rows = inputs.loc[inputs.batch.eq(s)].merge(labels,how='left',on=KEY+['batch'],validate='one_to_one')
            scored, record = fit_one(rows,rna,study,s,t)
            exports.append(scored)
            trace.extend(record)
    out = dest/'scores.csv.gz'
    pd.concat(exports,ignore_index=True).to_csv(out,index=False,compression={'method':'gzip','mtime':0})
    pd.DataFrame(trace,columns=['study','source','component','endpoint','ridge','inner_mse','selected']).to_csv(dest/'training.csv',index=False)
    (dest/'scores.sha256').write_text(sha256(out.read_bytes()).hexdigest()+'  scores.csv.gz\n')


if __name__=='__main__':
    fit(Path(__file__).resolve().parent)
