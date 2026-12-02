"""Gene-weighted prediction-loss decomposition with re-projection on every draw."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import LinAlgError, lstsq, solve
from threadpoolctl import threadpool_limits

from project_errors import inputs, make_panel

def weighted_projection(pairs, responses, draws, genes):
    n_gene=len(genes)
    first,second=np.searchsorted(genes,pairs).T
    obs=np.hstack([a[:,:2] for a in responses.values()])
    adj=np.zeros((n_gene,n_gene))
    adj[first,second]=adj[second,first]=1
    sums=np.zeros((obs.shape[1],n_gene,n_gene))
    sums[:,first,second]=sums[:,second,first]=obs.T
    squares=sums**2
    records=[]
    for start in range(0,len(draws),32):
        node=draws[start:start+32].astype(float).T
        degrees=adj@node
        weighted_sums=sums@node
        masses=np.sum(degrees*node,axis=0)/2
        sse=np.sum(node[None,:,:]*(squares@node),axis=1)/2
        for i in range(node.shape[1]):
            u=node[:,i]
            selected=(u>0)&(degrees[:,i]>0)
            v=u[selected]
            gram=adj[np.ix_(selected,selected)]*v[:,None]*v[None,:]
            gram.flat[::len(v)+1]+=v*degrees[selected,i]
            rhs=v[:,None]*weighted_sums[:,selected,i].T
            try:
                beta=solve(gram,rhs,assume_a='pos',check_finite=False)
            except LinAlgError:
                beta=lstsq(gram,rhs,check_finite=False)[0]
            energy=np.einsum('ij,ij->j',beta,rhs)/masses[i]
            total=sse[:,i]/masses[i]
            rem=total-energy
            assert rem.min()>-1e-13
            records.append([total,energy,rem])
    measured=np.array(records)
    deltas=measured[:,:,0::2]-measured[:,:,1::2]
    dirs=np.array([k[0] for k in responses.keys()])
    for d in [1,2]:
        gain=deltas[:,:,dirs==d].mean(axis=2)
        arm0=measured[:,:,0::2][:,:,dirs==d].mean(axis=2)
        assert np.max(np.abs(gain[:,0]-gain[:,1:].sum(axis=1)))<1e-12
        yield d, gain, 100*gain/arm0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--atr-root',required=True,type=Path)
    parser.add_argument('--parpi-root',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    blocks=list(inputs(args.atr_root,args.parpi_root))
    genes_by_panel={key:np.unique(np.concatenate([x[['hgnc_a','hgnc_b']].to_numpy().ravel() for name,x in blocks
                                                if name.startswith(key)])) for key in ['ATR','PARPi']}
    measurements=[]
    with threadpool_limits(limits=1):
        for name,rows in blocks:
            pairs,ys=make_panel(rows)
            genes=genes_by_panel[name.split()[0]]
            rng=np.random.default_rng(20261130)
            draws=rng.multinomial(len(genes),np.full(len(genes),1/len(genes)),size=2000)
            draws=np.vstack([np.ones(len(genes)),draws])
            for d,gain,relative in weighted_projection(pairs,ys,draws,genes):
                for k,key in enumerate(['total','parent','combination']):
                    q=np.quantile(gain[1:,k],[.025,.975])
                    r=np.quantile(relative[1:,k],[.025,.975])
                    measurements.append(dict(panel=name,input_rep=d,component=key,gain=gain[0,k],
                        gain_lo=q[0],gain_hi=q[1],reduction_pct=relative[0,k],pct_lo=r[0],pct_hi=r[1]))
    out=pd.DataFrame(measurements)
    base=pd.read_csv(args.out/'components.csv').set_index(['panel','input_rep'])
    for r in out.itertuples():
        assert abs(base.loc[(r.panel,r.input_rep),r.component+'_gain']-r.gain)<1e-12
    out.to_csv(args.out/'gene_reweight.csv',index=False)
    print(out[out.component.eq('combination')].to_string(index=False))

if __name__=='__main__':
    main()
