"""Matched ATR kernel + a training-only ridge term for shared parents."""
from pathlib import Path
import argparse
import gc
import json
import sys
import time
import hashlib

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
PENALTIES = (1.0, 10.0, 100.0, 1000.0, float('inf'))

def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def fit_path(rows, y, fit, query, source, rep, seed, config, penalties):
    from atr_core import FeatureBank
    from blocked import pad_features
    bank = FeatureBank(source/'data', rows, fit, rep, seed=seed)
    features = pad_features(bank, config)
    del bank
    gc.collect()
    columns = rows[['hgnc_a','hgnc_b']].to_numpy()
    genes = np.unique(columns[fit])
    geneid = {g:i for i,g in enumerate(genes)}
    def incidence(idx):
        idxcol = np.array([[geneid.get(g,-1) for g in row] for row in columns[idx]]).ravel()
        keep = idxcol>=0
        return csr_matrix((np.ones(keep.sum()), (np.repeat(np.arange(len(idx)),2)[keep], idxcol[keep])),shape=(len(idx),len(genes)))
    Z, Q = incidence(fit), incidence(query)
    Zbar = np.asarray(Z.mean(axis=0)).ravel()
    mu = features[fit].mean(axis=0)
    x = features[fit] - mu
    q = features[query] - mu
    del features
    yy = y[fit]-y[fit].mean()
    gram = x.T @ x
    gram.flat[::len(gram)+1] += config['alpha']
    factor = cho_factor(gram, lower=True, check_finite=False, overwrite_a=True)
    w0 = cho_solve(factor, x.T @ yy, check_finite=False)
    # Schur complement, equivalent to ordinary ridge on concatenated designs.
    B = np.asarray(Z.T@x).T - x.sum(axis=0)[:,None]*Zbar
    proj = cho_solve(factor, B, check_finite=False)
    schur = (Z.T@Z).toarray() - len(fit)*np.outer(Zbar,Zbar) - B.T@proj
    rhs = np.asarray(Z.T@yy).ravel()-Zbar*yy.sum() - B.T@w0
    qparent = Q.toarray()-Zbar-q@proj
    base = y[fit].mean()+q@w0
    out = {}
    for penalty in penalties:
        if np.isinf(penalty):
            b=np.zeros(len(genes))
        else:
            A = schur.copy(); A.flat[::len(A)+1] += penalty
            b=cho_solve(cho_factor(A,lower=True,check_finite=False),rhs,check_finite=False)
        out[penalty]=(base+qparent@b,b)
    return out, base, genes

def run(job, source, output):
    start=time.monotonic()
    dest=output/job;dest.mkdir(parents=True,exist_ok=True)
    spec_name, direction=job.rsplit('_D',1); rep=int(direction[0]);target=3-rep
    spec_path=source/'protocol/splits'/f'{spec_name}.json'; spec=json.loads(spec_path.read_text())
    config_path=source/'results'/job/'selected_configs.json'
    config=json.loads(config_path.read_text())['PaD']
    rows=pd.read_csv(source/'data/eligible_features.csv').set_index('row_id').loc[spec['universe']].reset_index()
    idx=pd.Index(rows.row_id)
    tr,va,fit,te=[idx.get_indexer(spec[k]) for k in ('inner_train','inner_dev','outer_train','outer_test')]
    assert min(min(tr),min(va),min(fit),min(te))>=0 and set(tr).isdisjoint(va) and set(fit)==set(tr)|set(va)
    assert set(fit).isdisjoint(te) and set(fit)|set(te)==set(range(len(rows)))
    assert not rows.duplicated(['hgnc_a','hgnc_b']).any() and len(fit)==12600 and len(te)==3150
    labpath=source/'protocol/training_labels'/f'{spec_name}.csv'
    key=f'rep{target}_target'
    labels=pd.read_csv(labpath,usecols=['row_id',key])
    assert set(labels.row_id)==set(rows.row_id.iloc[fit])
    y=labels.set_index('row_id').reindex(idx)[key].to_numpy()
    assert np.isnan(y[te]).all() and np.isfinite(y[fit]).all()
    candidates,_,_=fit_path(rows,y,tr,va,source,rep,spec['landmark_seed'],config,PENALTIES)
    errors={alpha:np.mean((y[va]-pred)**2) for alpha,(pred,_) in candidates.items()}
    chosen=max(a for a,v in errors.items() if v<=min(errors.values())+1e-10)
    inner_time=time.monotonic()-start
    full,old,genes=fit_path(rows,y,fit,te,source,rep,spec['landmark_seed'],config,[chosen])
    prediction,b=full[chosen]
    query=rows.loc[te,['row_id','pair_id','gene_a','gene_b','hgnc_a','hgnc_b']].copy()
    query=query.assign(repeat=spec['repeat'],fold=spec['fold'],input_rep=rep,target_rep=target,pad_old_refitted=old,pad_new=prediction)
    query.to_csv(dest/'predictions.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    pd.DataFrame(dict(gene=genes,coefficient=b)).to_csv(dest/'gene_coefficients.csv',index=False)
    pd.DataFrame([{'parent_penalty':str(a),'inner_mse':v,'selected':a==chosen} for a,v in errors.items()]).to_csv(dest/'inner.csv',index=False)
    archived=pd.read_csv(source/'results'/job/'outer_predictions.csv')
    pp=archived[archived.model.eq('PaD')].set_index('row_id').loc[query.row_id,'prediction']
    maxerr=float(np.max(np.abs(pp.to_numpy()-old)))
    if maxerr>1e-7: raise ValueError((job,'old predictions differ',maxerr))
    receipt=dict(job=job, config=config, parent_penalty=str(chosen), max_error_old=maxerr, n_train=len(tr),n_dev=len(va),n_fit=len(fit),n_test=len(te),n_genes=len(genes),inner_s=inner_time,total_s=time.monotonic()-start,split_sha256=checksum(spec_path),labels_sha256=checksum(labpath),kernel_cfg_sha256=checksum(config_path),prediction_sha256=checksum(dest/'predictions.csv.gz'))
    (dest/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(job,chosen,maxerr,round(receipt['total_s'],2),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--threads',default=2,type=int)
    p.add_argument('jobs',nargs='*')
    a=p.parse_args();sys.path.insert(0,str(a.source/'code'))
    jobs = a.jobs or sorted(x.name for x in (a.source/'results').glob('r*_f*_D*_Y*'))
    with threadpool_limits(a.threads):
        for job in jobs:run(job,a.source,a.output)

if __name__=='__main__':main()
