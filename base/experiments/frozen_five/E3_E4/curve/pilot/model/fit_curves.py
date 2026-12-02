"""Train a shared monotone response curve within each endpoint-excluded outer fold."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
import torch

ROOT = Path(__file__).resolve().parents[1]
DT = torch.float64
BOUNDS = ((-np.log(16), np.log(16)), (-np.log(4), np.log(4)))
CHECK_SHIFT = (0.15, -0.12)


def tensor(x):
    return torch.as_tensor(x, dtype=DT)


def curve_at(abs_r, eta, gamma):
    positive = abs_r > 0
    t = torch.log(torch.where(positive, abs_r, torch.ones_like(abs_r)) / 0.3)
    logit = -eta + gamma.exp() * t.relu() - (-gamma).exp() * (-t).relu()
    return positive * logit.sigmoid()


def curve_np(abs_r, eta, gamma):
    t = np.log(np.where(abs_r > 0, abs_r, 1.) / .3)
    return (abs_r > 0) * expit(-eta + np.exp(gamma)*np.maximum(t, 0) - np.exp(-gamma)*np.maximum(-t, 0))


class Panel:
    def __init__(self, root=ROOT):
        base = root/'base'
        p = base/'PaD'/'data'/'prepared'
        with np.load(p/'KEGG.npz') as f, np.load(root/'feature'/'rho_inputs.npz') as q:
            self.rows = pd.read_csv(p/'KEGG.csv')
            self.y = np.asarray(f['y'], int)
            self.p = f['p']
            self.odd_fixed = f['odd'][:,:7]
            self.abs_r = tensor(q['abs_r'])
            self.proximity = tensor(q['proximity']/q['odd_scale'])
            assert list(q['a']) == list(self.rows.a) and list(q['b']) == list(self.rows.b)
            # The 23-dimensional RBF uses all original dimensions and their original dimension divisor.
            # Only the squared differences in slots 7 (odd) and 10 (even) will be added dynamically.
            xd = np.delete(f['xd'], [7,10],axis=1)
            xp = f['xp']
            fixed_distance = ((xp[:,None]-xp[None])**2).mean(axis=2) + ((xd[:,None]-xd[None])**2).sum(axis=2)/23
            self.joint_fixed = tensor(np.exp(-2*fixed_distance))
        self.choices = json.loads((base/'results'/'jonikas'/'PaD_choices.json').read_text())
        self.reference = pd.read_csv(base/'results'/'jonikas'/'PaD_predictions.csv')
        self.groups = {k:np.flatnonzero(self.rows.pair==k) for k in dict.fromkeys(self.rows.pair)}
        self.allowed = {}
        for k, rows in self.groups.items():
            a,b = self.rows.loc[rows[0],['a','b']]
            valid = ~self.rows.a.isin([a,b]) & ~self.rows.b.isin([a,b])
            self.allowed[k] = np.flatnonzero(valid)
        self.abs_grid = np.unique(np.r_[np.linspace(0, float(self.abs_r.max()), 401), .3])


class RidgeBatch:
    """Vectorize endpoint-disjoint fits with padding, but compute every scale on real training rows only."""
    def __init__(self, panel, splits, theta, ridge):
        self.theta = theta
        n = max(len(tr) for tr, _ in splits)
        n_q = len(splits[0][1])
        idx = np.zeros((len(splits), n+n_q), int)
        keep = np.zeros((len(splits), n), bool)
        for i,(tr, query) in enumerate(splits):
            assert len(query)==n_q and not np.intersect1d(tr,query).size
            idx[i,:len(tr)] = tr
            idx[i,n:] = query
            keep[i,:len(tr)] = True
        width = keep.sum(axis=1)
        tr_idx = idx[:,:n]
        self.rows = torch.as_tensor(idx)
        self.keep = torch.as_tensor(keep)
        self.width = tensor(width)
        self.n = n
        ytr = panel.y[tr_idx]
        pos = (ytr*keep).sum(axis=1)
        neg = width-pos
        self.ridge_diag = tensor(np.where(keep, np.where(ytr>0, 2*np.maximum(pos,1)[:,None], 2*np.maximum(neg,1)[:,None])*ridge, 1.))
        self.rhs = tensor((2*ytr-1)*keep)
        self.query_y = tensor(panel.y[idx[:,n:]]).flatten()
        self.valid_tt = self.keep[:,:,None] & self.keep[:,None,:]
        self.kp = 0.
        if theta[0]:
            p = panel.p[idx]
            rms_p = np.sqrt((p[:,:n]**2*keep).sum(axis=1)/width)
            p = p / np.where(rms_p<1e-8,1.,rms_p)[:,None]
            self.kp = tensor(theta[0]*p[:,:,None]*p[:,None,:n])
        if theta[1]:
            o = panel.odd_fixed[idx]
            rms = np.sqrt((o[:,:n]**2*keep[:,:,None]).sum(axis=1)/width[:,None])
            o = np.clip(o/np.where(rms<1e-8,1.,rms)[:,None,:],-8,8)
            self.odd_gram = tensor(o @ o[:,:n,:].transpose(0,2,1))
            self.odd_norm = tensor((o[:,:n]**2*keep[:,:,None]).sum(axis=(1,2))/width)
        self.gram_idx = self.rows[:,:,None]*len(panel.y) + self.rows[:,None,:n]
        self.t = panel
        self.inner_train_min = int(width.min())
        self.inner_train_max = int(width.max())

    def predict(self, eta, gamma):
        rho = curve_at(self.t.abs_r,eta,gamma)
        odd = torch.tanh(self.t.proximity*rho)
        kernel = self.kp
        if self.theta[2]:
            distance = (odd[:,None]-odd[None])**2 + (rho[:,None]-rho[None])**2
            joint = self.t.joint_fixed * torch.exp((-2./23)*distance)
            kernel = kernel + self.theta[2]*joint.flatten()[self.gram_idx]
        if self.theta[1]:
            o = odd[self.rows]
            var = (o[:,:self.n].square()*self.keep).sum(dim=1)/self.width
            scale = torch.where(var<1.e-16, 1., torch.sqrt(torch.clamp(var,min=1.e-16)))
            o = torch.clamp(o/scale[:,None],-8,8)
            gram = self.odd_gram + o[:,:,None]*o[:,None,:self.n]
            norm = self.odd_norm + (o[:,:self.n].square()*self.keep).sum(dim=1)/self.width
            kernel = kernel + self.theta[1]*gram/torch.clamp(norm,min=1.e-8)[:,None,None]
        k_train = kernel[:,:self.n]*self.valid_tt + torch.diag_embed(self.ridge_diag)
        alphas = torch.linalg.solve(k_train,self.rhs.unsqueeze(-1))
        return (kernel[:,self.n:]@alphas).flatten()


def batch_for(panel, outer, inner):
    c = next(c for c in panel.choices if c['group']==outer)
    train, test = panel.allowed[outer], panel.groups[outer]
    assert list(test)==c['test_indices'] and len(train)==c['n_train']
    if inner:
        splits = []
        for name, query in panel.groups.items():
            if np.intersect1d(train,query).size:
                assert np.isin(query,train).all()
                inner_train = np.intersect1d(train,panel.allowed[name])
                splits.append((inner_train,query))
        assert np.array_equal(np.sort(np.concatenate([v for _,v in splits])),train)
    else:
        splits = [(train,test)]
    return RidgeBatch(panel,splits,c['weights'],c['regularization'])


class TrainingObjective:
    def __init__(self, batch):
        self.batch = batch
        self.y = 2*batch.query_y-1
        n_pos = (self.y>0).sum()
        n_neg = (self.y<0).sum()
        assert n_pos and n_neg
        self.weights = torch.where(self.y>0,0.5/float(n_pos),0.5/float(n_neg)).to(DT)
        self.u = tensor(np.arange(1,20)/20.)
        self.r = .3*self.u/(1-self.u)

    def details(self, eta, gamma):
        score = self.batch.predict(eta,gamma)
        unpenalized = ((score-self.y).square()*self.weights).sum()
        penalty = .05*(curve_at(self.r,eta,gamma)-self.u).square().mean()
        return unpenalized, penalty

    def __call__(self, params):
        x = tensor(np.array(params)).requires_grad_(True)
        eta = x[0]
        gamma = x[1] if len(params)==2 else torch.zeros_like(eta)
        l,p = self.details(eta,gamma)
        obj = l+p
        grad, = torch.autograd.grad(obj,x)
        return float(obj.detach()), grad.detach().numpy()


def worker_init():
    global PANEL
    torch.set_num_threads(1)
    torch.set_default_dtype(DT)
    PANEL = Panel()


def fit_fold(number):
    panel = PANEL
    c = panel.choices[number]
    key = c['group']
    inner = batch_for(panel,key,True)
    outer = batch_for(panel,key,False)
    criterion = TrainingObjective(inner)
    output = panel.reference.loc[c['test_indices'],['a','b','target','pair']].rename(columns={'a':'gene_a','b':'gene_b','target':'label','pair':'pair_id'}).copy()
    output['row_id'] = output.index
    curves = pd.DataFrame({'pair_id':key,'r_abs':panel.abs_grid})
    params = []
    numerical = None
    if number in (0,1):
        x0 = np.array(CHECK_SHIFT)
        loss,g = criterion(x0)
        eps = 1e-5
        differences = []
        for v in np.eye(2)*eps:
            fd = (criterion(x0+v)[0]-criterion(x0-v)[0])/(2*eps)
            differences.append(fd)
        numerical = dict(pair_id=key,autodiff=g.tolist(),central_diff=differences,at=x0.tolist(),step=eps,
                         max_abs_error=float(np.max(np.abs(g-differences))))
        assert numerical['max_abs_error']<1e-5
    identity = criterion([0.,0.])[0]
    for arm,n_params in [('A',0),('B',1),('C',2)]:
        eta = gamma = 0.
        if n_params:
            start = np.zeros(n_params)
            result = minimize(criterion,start,jac=True,method='L-BFGS-B',bounds=BOUNDS[:n_params],
                              options={'maxiter':40,'gtol':1e-6,'ftol':1e-10})
            eta = result.x[0]
            if n_params==2: gamma = result.x[1]
            diag = dict(n_iter=result.nit,n_eval=result.nfev,converged=bool(result.success),termination=str(result.message),
                        max_abs_gradient=float(np.abs(result.jac).max()),at_boundary=bool(any(min(abs(x-lo),abs(x-hi))<1e-7 for x,(lo,hi) in zip(result.x,BOUNDS))))
        else:
            diag = dict(n_iter=0,n_eval=0,converged=True,termination='fixed',max_abs_gradient=np.nan,at_boundary=False)
        with torch.no_grad():
            l,p = criterion.details(tensor(eta),tensor(gamma))
            pred = outer.predict(tensor(eta),tensor(gamma)).numpy()
        if arm=='A':
            assert np.max(np.abs(pred-panel.reference.loc[c['test_indices'],'score']))<1.e-8
        theta = c['weights']
        params.append(dict(pair_id=key,arm=arm,eta=eta,gamma=gamma,theta_P=theta[0],theta_D=theta[1],theta_J=theta[2],
                           **{'lambda':c['regularization']},n_outer_train=c['n_train'],n_inner_rows=int(inner.query_y.numel()),
                           n_inner_groups=int(inner.query_y.numel()//2),min_inner_train=inner.inner_train_min,max_inner_train=inner.inner_train_max,
                           initial_objective=identity,inner_balanced_mse=float(l),shape_penalty=float(p),final_objective=float(l+p),**diag))
        output['F_'+arm] = pred
        curves['rho_'+arm] = curve_np(panel.abs_grid,eta,gamma)
    return params, output, curves, numerical


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--first',type=int,default=0)
    p.add_argument('--stop',type=int,default=84)
    p.add_argument('--output',type=Path,default=ROOT/'model'/'results')
    args = p.parse_args()
    params, predictions, curves, finite_checks = [], [], [], []
    folds = range(args.first,args.stop)
    if args.workers==1:
        worker_init()
        iterator = map(fit_fold,folds)
    else:
        pool = ProcessPoolExecutor(max_workers=args.workers,initializer=worker_init)
        iterator = pool.map(fit_fold,folds,chunksize=1)
    for i,(pars, tab, grid, check) in enumerate(iterator):
        params.extend(pars)
        predictions.append(tab)
        curves.append(grid)
        if check: finite_checks.append(check)
        if i%10==0: print(f'Completed outer group {i+args.first+1}',flush=True)
    if args.workers>1: pool.shutdown()
    args.output.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(params).to_csv(args.output/'params.csv', index=False)
    pd.concat(predictions).sort_values('row_id').to_csv(args.output/'predictions.csv',index=False)
    pd.concat(curves).to_csv(args.output/'curves.csv',index=False)
    (args.output/'gradient_checks.json').write_text(json.dumps(finite_checks,indent=2)+'\n')


if __name__=='__main__':
    main()
