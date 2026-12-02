"""Native PARPi frozen two-arm kernel fit, producing only prediction and probe outputs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.linalg import solve
from threadpoolctl import threadpool_limits

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'atr/engine'))
from fit_alignment import exp_distances, kernels, view


def block(indices, ev, dv):
    ec, es = exp_distances(ev[0][indices], ev[1][indices], ev)
    dc, ds = exp_distances(dv[0][indices], dv[1][indices], dv)
    return ec, es, dc, ds


def raw_scores(exps, indices, lookup):
    ec,es,dc,ds = exps
    diff = .25*(ec.astype(np.float64)-es)*(dc.astype(np.float64)-ds)
    matches = lookup[indices]
    self_rows = np.flatnonzero(matches>=0)
    diff[self_rows,matches[self_rows]]=0.
    return np.einsum('ij,ij->i',diff,diff), diff.shape[1]-(matches>=0).astype(np.int64)


class RidgeStats:
    """Combine centered block covariance statistics without retaining a full design."""
    def __init__(self, whitener):
        self.map = whitener
        self.n = 0
        r = whitener.shape[1]
        self.mean = np.zeros(r)
        self.rhs = np.zeros(r)
        self.gram = np.zeros((r,r))
        self.ym = 0.

    def add(self, kernel, y):
        features = kernel.astype(np.float64) @ self.map
        mu, ym = features.mean(axis=0), y.mean()
        delta,dy = mu-self.mean,ym-self.ym
        n = len(y)
        w = self.n*n/(self.n+n)
        features -= mu
        self.gram += features.T @ features
        self.gram += w*np.outer(delta,delta)
        self.rhs += features.T @ (y-ym) + w*delta*dy
        self.mean += (n/(self.n+n))*delta
        self.ym += (n/(self.n+n))*dy
        self.n += n

    def collapse(self, alpha):
        self.gram.flat[::len(self.gram)+1] += alpha
        beta = solve(self.gram,self.rhs,assume_a='pos',check_finite=False)
        res = np.linalg.norm(self.gram@beta-self.rhs)/max(1e-30,np.linalg.norm(self.rhs))
        if res>1e-7:
            raise ValueError(('ridge residual',res))
        return self.map@beta, float(self.ym-self.mean@beta), float(res)


def native_checks(bank, rows, fit, query, rep, seed, data, ev, dv, norms):
    from atr_core import FeatureBank
    from run_kernel import components_subset
    from pad_shared import swap_rows
    q = np.r_[fit[np.linspace(0,len(fit)-1,8,dtype=int)],query[np.linspace(0,len(query)-1,8,dtype=int)]]
    native, pars = components_subset(bank,64,.1,1.,1536,q,chunk=32)
    ours = kernels(*block(q,ev,dv),*norms)[0]
    err=float(np.max(np.abs(ours-native['J'])))
    assert err==0 and pars['J_norm']==norms[0]
    flipped = swap_rows(rows,rep)
    alternate = FeatureBank(data,flipped,fit,rep,seed=seed,state=bank.state)
    x,xs = alternate.E(64)
    for original, swapped, first, second in [(ev[0],ev[1],x,xs),(dv[0],dv[1],alternate.d,alternate.ds)]:
        assert np.array_equal(original[query],second[query]) and np.array_equal(swapped[query],first[query])
    return dict(native_checked_entries=int(ours.size),native_normalized_kernel_maxdiff=err,
                reencoded_query_swaps=int(len(query)))


def run(args):
    from parpi_inputs import read_training
    vendor=args.release/'engine/studies/parpi_optimization_v2/code'
    sys.path.insert(0,str(vendor))
    sys.path.insert(0,str(vendor/'vendor'))
    from atr_core import FeatureBank,nystrom
    started=time.monotonic()
    data,rows,fit,query,y=read_training(args.original,args.matched,args.release,args.year,args.rep)
    assert np.isnan(y[query]).all() and np.isfinite(y[fit]).all()
    bank=FeatureBank(data,rows,fit,args.rep,seed=args.seed,max_landmarks=1536)
    land=bank.land
    assert len(land)==1536 and np.isin(land,fit).all()
    ev=view(*bank.E(64),land,bank.ref,fit,.1)
    dv=view(bank.d,bank.ds,land,bank.ref,fit,1.)
    norms=(float(np.mean(.5*(1+ev[-1]*dv[-1]))),
           float(np.mean(.25*(1+ev[-1])*(1+dv[-1]))))
    checks=native_checks(bank,rows,fit,query,args.rep,args.seed,data,ev,dv,norms)
    land_kernels=kernels(*block(land,ev,dv),*norms)
    stats=[]
    diagnostics=[]
    for gram in land_kernels:
        _,whitener,diag=nystrom(gram,np.arange(len(land)))
        stats.append(RidgeStats(whitener))
        diagnostics.append(diag)
    del land_kernels, _, gram, whitener
    loc=np.r_[fit,query]
    p=np.full((len(loc),2),np.nan)
    probe_ssq=np.empty(len(loc))
    probe_n=np.empty(len(loc),dtype=np.int64)
    lookup=np.full(len(rows),-1,dtype=int)
    lookup[land]=np.arange(len(land))
    max_identity,max_swap=0.,0.
    for part, shift in [(fit,0),(query,len(fit))]:
        if shift:
            collapsed=[stat.collapse(.01) for stat in stats]
            for stat in stats:
                assert stat.n==len(fit)
            del stats
        for start in range(0,len(part),256):
            ix=part[start:start+256]
            sl=slice(shift+start,shift+start+len(ix))
            exps=block(ix,ev,dv)
            ks=kernels(*exps,*norms)
            probe_ssq[sl],probe_n[sl]=raw_scores(exps,ix,lookup)
            e1,e2,d1,d2=[a[:1].astype(np.float64) for a in exps]
            identity=.5*(e1*d1+e2*d2)-.25*(e1+e2)*(d1+d2)-.25*(e1-e2)*(d1-d2)
            max_identity=max(max_identity,float(np.abs(identity).max()))
            if shift:
                ec,es,dc,ds=exps
                s_ks=kernels(es,ec,ds,dc,*norms)
                for k,(matrix,swapped) in enumerate(zip(ks,s_ks)):
                    max_swap=max(max_swap,float(np.max(np.abs(matrix-swapped))))
                    slope,base,_=collapsed[k]
                    p[sl,k]=matrix.astype(np.float64)@slope+base
            else:
                for stat,matrix in zip(stats,ks):
                    stat.add(matrix,y[ix])
    assert max_identity<1e-12 and max_swap==0
    assert np.isfinite(p[len(fit):]).all() and np.isnan(p[:len(fit)]).all()
    assert np.unique(probe_n,return_counts=True)[1].tolist()==[len(land),len(loc)-len(land)]
    args.out.mkdir(parents=True,exist_ok=True)
    path=args.out/'seed.npz'
    np.savez_compressed(path,row_id=rows.row_id.to_numpy()[loc],probe_ssq=probe_ssq,probe_n=probe_n,
                        pred_sync=p[:,0],pred_ind=p[:,1],landmark_row_id=rows.row_id.to_numpy()[land],
                        is_query=np.isin(loc,query))
    original_code={name:hashlib.sha256((vendor/name).read_bytes()).hexdigest()
                   for name in ['vendor/atr_core.py','vendor/run_kernel.py','pad_shared.py']}
    checks.update(dict(seed_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),year=args.year,rep=args.rep,
                       seed=args.seed,n_fit=len(fit),n_query=len(query),landmarks=1536,pca=64,
                       rna_bandwidth=.1,functional_bandwidth=1.,alpha=.01,read_query_targets=False,
                       sync_diag=norms[0],ind_diag=norms[1],max_swap=max_swap,max_raw_identity=max_identity,
                       nystrom_diagnostics=diagnostics,solver_residuals=[c[2] for c in collapsed],
                       original_code=original_code,elapsed_seconds=time.monotonic()-started))
    (args.out/'receipt.json').write_text(json.dumps(checks,indent=2)+'\n')
    print(args.year,args.rep,args.seed,len(query),round(checks['elapsed_seconds'],2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ['original','matched','release','out']:
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--year',type=int,choices=[2022,2023],required=True)
    parser.add_argument('--rep',type=int,choices=[1,2],required=True)
    parser.add_argument('--seed',type=int,choices=[20281128,20281129,20281130],required=True)
    parser.add_argument('--threads',type=int,default=2)
    args=parser.parse_args()
    with threadpool_limits(args.threads):
        run(args)


if __name__=='__main__':
    main()
