"""Run the locked, training-only equal-budget ATR alignment sensitivity."""
import argparse
import gc
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits

ARMS = ("sync", "independent")
GRID = list(itertools.product((0.1, 0.5), (1., 2., 4.)))
ROOT = Path(__file__).resolve().parent
LOCK_SHA = "62621c6973e0e0cd03111236c9337dce91904cbc933cde7c18fea1bae7a72ca0"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def kernel(bank, we, wd, arm):
    ea, eb, ed, _ = bank.distance("E", 64)
    da, db, dd, _ = bank.distance("D")
    ex = np.exp(-we * ed[bank.fit_indices])
    dx = np.exp(-wd * dd[bank.fit_indices])
    if arm == "sync":
        norm = float(np.mean(.5 * (1 + ex * dx)))
    else:
        norm = float(np.mean(.25 * (1 + ex) * (1 + dx)))
    out = np.empty_like(ea)
    for start in range(0, len(ea), 384):
        sl = slice(start, start + 384)
        ec, es = np.exp(-we * ea[sl]), np.exp(-we * eb[sl])
        dc, ds = np.exp(-wd * da[sl]), np.exp(-wd * db[sl])
        if arm == "sync":
            out[sl] = .5 * (ec * dc + es * ds) / norm
        else:
            out[sl] = .25 * (ec + es) * (dc + ds) / norm
    return out, norm


def ridge_dev_path(K, landmarks, y, tr, dev, alphas):
    """Fit the original Nyström ridge path using centered landmark coordinates.

    Covariances are computed before whitening, an algebraic regrouping of
    atr_core.nystrom followed by atr_core.ridge_path. Avoids forming all
    query-by-whitened-feature products separately for each ridge candidate.
    """
    W = K[landmarks].astype(float)
    val, vec = eigh(.5 * (W + W.T), check_finite=False)
    if val[0] < -1e-4:
        raise ValueError(("non_PSD_kernel", float(val[0])))
    keep = val > max(float(val[-1]) * 1e-8, 1e-10)
    inv = vec[:, keep] / np.sqrt(val[keep])[None, :]
    x = K[tr].astype(float)
    mu = x.mean(axis=0)
    x -= mu
    ymean = y[tr].mean()
    cross = x.T @ (y[tr] - ymean)
    cov = x.T @ x
    del x
    gram = (inv.T @ cov) @ inv
    rhs = inv.T @ cross
    vals, vecs = eigh(.5 * (gram + gram.T), check_finite=False)
    if vals[0] < -1e-7:
        raise ValueError(("non_PSD_covariance", float(vals[0])))
    vals = np.maximum(vals, 0.)
    coeff = vecs @ ((vecs.T @ rhs)[:, None] / (vals[:, None] + alphas[None, :]))
    pred = (K[dev].astype(float) - mu) @ (inv @ coeff) + ymean
    mse = ((pred - y[dev, None]) ** 2).mean(axis=0)
    return mse, int(keep.sum())


def run(prepared, output, split, rep, core):
    begin = time.monotonic()
    folder = output / f"{split}_D{rep}_Y{3-rep}"
    if (folder / "training_complete.json").exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    def log(event):
        print(f"{split} D{rep} {time.monotonic()-begin:.1f}s {event}", flush=True)
    spec = json.loads((prepared/'protocol'/'splits'/f'{split}.json').read_text())
    rows = pd.read_csv(prepared/'data'/'eligible_features.csv').set_index('row_id').loc[spec['universe']].reset_index()
    ix = pd.Index(rows.row_id)
    tr, dv, fit, te = [ix.get_indexer(spec[key]) for key in ('inner_train','inner_dev','outer_train','outer_test')]
    assert all((i >= 0).all() for i in [tr, dv, fit, te])
    # The gene-blocked inner split buffers single-overlap records until outer refit.
    buf = ix.get_indexer(spec['inner_buffer'])
    assert (buf >= 0).all()
    assert set(tr).isdisjoint(dv) and set(tr).isdisjoint(buf) and set(dv).isdisjoint(buf)
    assert set(tr) | set(dv) | set(buf) == set(fit) and set(fit).isdisjoint(te)
    labels_path = prepared/'protocol'/'training_labels'/f'{split}.csv'
    target = f'rep{3-rep}_target'
    labels = pd.read_csv(labels_path, usecols=['row_id', target]).set_index('row_id')[target]
    assert set(labels.index) == set(rows.row_id.iloc[fit])
    y = labels.reindex(rows.row_id).to_numpy(float)
    assert np.isnan(y[te]).all() and np.isfinite(y[fit]).all()
    trials = []
    bank = core.FeatureBank(prepared/'data',rows,tr,rep,seed=spec['landmark_seed'])
    audit = {"protocol_sha256": LOCK_SHA, "inner_fit": bank.audit, "training_labels_sha256": core.sha(labels_path),
             "source_sha256": core.sha(__file__), "atr_core_sha256": core.sha(prepared/'code'/'atr_core.py'),
             "split_sha256": core.sha(prepared/'protocol'/'splits'/f'{split}.json'),
             "outer_labels_loaded": False, "inner_landmark_sha256": digest(bank.land.tobytes())}
    for we, wd in GRID:
        for arm in ARMS:
            K, norm = kernel(bank, we, wd, arm)
            mse, rank = ridge_dev_path(K, bank.land, y, tr, dv, core.ALPHAS)
            for alpha, value in zip(core.ALPHAS, mse):
                trials.append(dict(arm=arm, we=we, wd=wd, alpha=float(alpha), dev_mse=float(value),
                                   rank=rank, inner_norm=norm))
            del K
        log(f"inner grid complete E{we} D{wd}")
    df = pd.DataFrame(trials)
    assert (df.groupby('arm').size() == 36).all()
    df.to_csv(folder/'inner_grid.csv',index=False)
    # Original solver chooses largest alpha within 1e-10 inside each bandwidth,
    # then lowest loss, larger alpha, smaller rank, smaller bandwidths.
    picks = []
    for _, group in df.groupby(['arm','we','wd']):
        near = group[group.dev_mse <= group.dev_mse.min() + 1e-10]
        picks.append(near.sort_values('alpha').iloc[-1].to_dict())
    chosen = {arm: min((r for r in picks if r['arm']==arm),
                       key=lambda r: (r['dev_mse'], -r['alpha'], r['rank'], r['we'], r['wd'])) for arm in ARMS}
    for obj in chosen.values():
        obj['rank'] = int(obj['rank'])
    (folder/'selected.json').write_text(json.dumps(chosen,indent=2)+'\n')
    del bank
    gc.collect()
    final = core.FeatureBank(prepared/'data',rows,fit,rep,seed=spec['landmark_seed'])
    audit['outer_fit'] = final.audit
    audit['outer_landmark_sha256'] = digest(final.land.tobytes())
    assert audit['inner_landmark_sha256'] != audit['outer_landmark_sha256']
    out = rows.iloc[te][['row_id','pair_id','gene_a','gene_b','hgnc_a','hgnc_b']].copy()
    out['split'], out['repeat'], out['fold'] = split, spec['repeat'], spec['fold']
    out['input_rep'], out['target_rep'] = rep, 3-rep
    audit['outer_numerics'] = {}
    for arm, chosen_cfg in chosen.items():
        K, norm = kernel(final, chosen_cfg['we'], chosen_cfg['wd'], arm)
        F, inv, nystrom = core.nystrom(K, final.land)
        pred, coeff, intercept, residual = core.fit_ridge(F, y, fit, chosen_cfg['alpha'])
        replay = K[te].astype(float) @ (inv @ coeff) + intercept
        discrepancy = float(np.max(np.abs(replay - pred[te])))
        assert discrepancy < 1e-7 and residual < 1e-7
        out['pred_' + arm] = replay
        audit['outer_numerics'][arm] = dict(norm=norm, replay_error=discrepancy, solver_residual=residual, **nystrom)
        del K, F, inv
    out.to_csv(folder/'predictions.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    audit['runtime_seconds'] = time.monotonic()-begin
    audit['predictions_sha256'] = core.sha(folder/'predictions.csv.gz')
    audit['inner_grid_sha256'] = core.sha(folder/'inner_grid.csv')
    core.dump(folder/'training_complete.json',audit)
    log('sealed')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=ROOT/'out')
    parser.add_argument('--jobs', nargs='+', required=True, help='example: r0_f0:1 r1_f4:2')
    parser.add_argument('--threads', type=int, default=1)
    args=parser.parse_args()
    assert digest((ROOT.parent/'protocol'/'ATR_ALIGNMENT_PROTOCOL.md').read_bytes()) == LOCK_SHA
    sys.path.insert(0, str(args.prepared.resolve()/'code'))
    import atr_core as core
    with threadpool_limits(limits=args.threads):
        for job in args.jobs:
            split, rep=job.split(':')
            run(args.prepared, args.output, split, int(rep), core)
