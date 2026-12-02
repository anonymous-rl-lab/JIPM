"""Refit the locked ATR synchronized and independently symmetrized pure product kernels."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist
from threadpoolctl import threadpool_limits


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def view(x, xs, land, ref, fit, width):
    anchors = x[land]
    scale = max(float(np.median(pdist(np.r_[x[ref], xs[ref]], "sqeuclidean"))), 1e-8)
    diagonal = (np.sum((x[fit] - xs[fit])**2, axis=1) / scale).astype(np.float32)
    return x, xs, anchors, scale, width, np.exp(-width * diagonal)


def exp_distances(x, xs, ref):
    _, _, landmarks, scale, width, _ = ref
    def calc(a):
        d = (cdist(a, landmarks, "sqeuclidean") / scale).astype(np.float32)
        return np.exp(-width * d)
    return calc(x), calc(xs)


def kernels(ec, es, dc, ds, diag_sync, diag_ind):
    return (.5 * (ec * dc + es * ds) / diag_sync,
            (.25 * (ec + es) * (dc + ds)) / diag_ind)


def raw_probe(ec, es, dc, ds, start, reverse_land):
    contrast = (ec.astype(np.float64) - es) * (dc.astype(np.float64) - ds) * .25
    matched_cols = reverse_land[start:start+len(ec)]
    rows = np.flatnonzero(matched_cols >= 0)
    contrast[rows, matched_cols[rows]] = 0.
    n = len(ec[0]) - (matched_cols >= 0)
    return np.sqrt(np.einsum('ij,ij->i', contrast, contrast) / n)


def reencoded_query(rows, bank, query, source, rep, spec, fit):
    """Exchange heads in the input table; use the fitted preprocessor, keep landmarks canonical."""
    from atr_core import FeatureBank
    flipped = rows.copy()
    pairs = [('gene_a','gene_b'), ('hgnc_a','hgnc_b'),
             (f'rep{rep}_ut_a',f'rep{rep}_ut_b'),
             (f'rep{rep}_drug_a',f'rep{rep}_drug_b')]
    for a,b in pairs:
        flipped.loc[query,a] = rows.loc[query,b].to_numpy()
        flipped.loc[query,b] = rows.loc[query,a].to_numpy()
    return FeatureBank(source/'data', flipped, fit, rep, seed=spec['landmark_seed'], state=bank.state)


def run_job(job, args):
    from atr_core import FeatureBank, nystrom, fit_ridge
    then = time.monotonic()
    source = args.source
    part,direction = job.rsplit('_D',1)
    rep = int(direction[0])
    target_rep = 3-rep
    split_path = source/'protocol/splits'/f'{part}.json'
    label_path = source/'protocol/training_labels'/f'{part}.csv'
    cfg_path = source/'results'/job/'selected_configs.json'
    spec = json.loads(split_path.read_text())
    cfg = json.loads(cfg_path.read_text())['joint']
    expected = {'family':'joint','pca':64,'m':1536,'we':.1,'wd':1.,'alpha':.01}
    assert all(cfg[k]==v for k,v in expected.items()), (job, cfg)
    rows = pd.read_csv(source/'data/eligible_features.csv').set_index('row_id').loc[spec['universe']].reset_index()
    indices = pd.Index(rows.row_id)
    fit, query = [indices.get_indexer(spec[k]) for k in ['outer_train','outer_test']]
    assert len(rows)==15750 and len(fit)==12600 and len(query)==3150
    assert min(fit)>=0 and min(query)>=0 and len(np.unique(np.r_[fit, query]))==len(rows)
    assert rows.pair_id.is_unique and rows.row_id.is_unique
    ykey = f'rep{target_rep}_target'
    labels = pd.read_csv(label_path, usecols=['row_id', ykey]).set_index('row_id')
    assert labels.index.is_unique and set(labels.index)==set(rows.row_id.iloc[fit])
    y = labels.reindex(indices)[ykey].to_numpy()
    assert np.isfinite(y[fit]).all() and np.isnan(y[query]).all()

    bank = FeatureBank(source/'data', rows, fit, rep, seed=spec['landmark_seed'])
    land = bank.land[:cfg['m']]
    assert len(np.unique(land))==len(land) and set(land).issubset(set(fit))
    ev = view(*bank.E(cfg['pca']), land, bank.ref, fit, cfg['we'])
    dv = view(bank.d, bank.ds, land, bank.ref, fit, cfg['wd'])
    ex, dx = ev[-1], dv[-1]
    norm_sync = float(np.mean(.5*(1+ex*dx)))
    norm_ind = float(np.mean(.25*(1+ex)*(1+dx)))
    matrices = [np.empty((len(rows),len(land)), dtype=np.float32) for _ in range(2)]
    reverse_land = np.full(len(rows), -1, dtype=int)
    reverse_land[land] = np.arange(len(land))
    scores = np.empty(len(rows))
    algebra_error = 0.
    for start in range(0, len(rows), 192):
        sl = slice(start,min(start+192,len(rows)))
        ec,es = exp_distances(ev[0][sl], ev[1][sl], ev)
        dc,ds = exp_distances(dv[0][sl], dv[1][sl], dv)
        sync,ind = kernels(ec,es,dc,ds,norm_sync,norm_ind)
        matrices[0][sl],matrices[1][sl] = sync,ind
        scores[sl] = raw_probe(ec,es,dc,ds,start,reverse_land)
        e1,e2,d1,d2 = [a[:2].astype(np.float64) for a in [ec,es,dc,ds]]
        diff = .5*(e1*d1+e2*d2)-.25*(e1+e2)*(d1+d2)-.25*(e1-e2)*(d1-d2)
        algebra_error = max(algebra_error,float(np.abs(diff).max()))
    assert algebra_error < 1e-12
    args.probes.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.probes/f'{job}.npz', row_id=rows.row_id.to_numpy(), score=scores,
                        landmark_row_id=indices[land].to_numpy())

    flip_input = reencoded_query(rows,bank,query,source,rep,spec,fit)
    flip_e,flip_es = flip_input.E(cfg['pca'])
    for first,swapped,mirror,mirror_swapped in [(ev[0],ev[1],flip_e,flip_es),(dv[0],dv[1],flip_input.d,flip_input.ds)]:
        assert np.array_equal(first[query],mirror_swapped[query]) and np.array_equal(swapped[query],mirror[query])
        assert np.array_equal(first[land],mirror[land])
    max_swaps = [0.,0.]
    for start in range(0,len(query),256):
        q = query[start:start+256]
        ec,es = exp_distances(flip_e[q],flip_es[q],ev)
        dc,ds = exp_distances(flip_input.d[q],flip_input.ds[q],dv)
        flipped_matrices = kernels(ec,es,dc,ds,norm_sync,norm_ind)
        for i,flipped in enumerate(flipped_matrices):
            max_swaps[i] = max(max_swaps[i],float(np.abs(flipped-matrices[i][q]).max()))
    assert max(max_swaps)==0., max_swaps
    del bank, flip_input, flip_e, flip_es
    dest = args.output/job
    dest.mkdir(parents=True,exist_ok=True)
    out = rows.loc[query,['row_id','pair_id','gene_a','gene_b','hgnc_a','hgnc_b']].copy()
    out = out.assign(repeat=spec['repeat'],fold=spec['fold'],input_rep=rep,target_rep=target_rep)
    diagnostics = {}
    for i,name in enumerate(['sync','independent']):
        matrix = matrices[i]
        f,w,info = nystrom(matrix,land)
        preds,coef,intercept,resid = fit_ridge(f,y,fit,cfg['alpha'])
        p = matrix[query].astype(float) @ (w @ coef) + intercept
        replay_error = float(np.abs(preds[query]-p).max())
        assert replay_error<1e-7 and resid<1e-7 and np.isfinite(p).all()
        out['pred_'+name] = p
        diagnostics[name] = dict(**info, solver_residual=float(resid), max_feature_landmark_replay_error=replay_error,
                                 max_swapped_query_kernel_error=max_swaps[i])
        del f,w,preds,coef,matrix
    out.to_csv(dest/'predictions.csv.gz', index=False, compression={'method':'gzip','mtime':0})
    receipt = dict(job=job, params=expected, train_n=len(fit),query_n=len(query),landmarks=len(land),
                   test_labels_loaded=False, train_label_sha256=sha(label_path), split_sha256=sha(split_path),
                   cfg_sha256=sha(cfg_path), original_atr_core_sha256=sha(source/'code/atr_core.py'),
                   sync_diag=norm_sync, independent_diag=norm_ind, raw_kernel_identity_absmax=algebra_error,
                   swap_n=len(query), probe_sha256=sha(args.probes/f'{job}.npz'), output_sha256=sha(dest/'predictions.csv.gz'),
                   fits=diagnostics, elapsed_seconds=round(time.monotonic()-then,3))
    (dest/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(job,len(query),receipt['elapsed_seconds'],flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--probes',required=True,type=Path)
    parser.add_argument('--threads',type=int,default=1)
    parser.add_argument('jobs',nargs='+')
    args = parser.parse_args()
    sys.path.insert(0,str(args.source/'code'))
    with threadpool_limits(args.threads):
        for job in args.jobs:
            run_job(job,args)


if __name__=='__main__':
    main()
