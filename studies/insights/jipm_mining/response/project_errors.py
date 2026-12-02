"""Partition error gains from the two frozen pure-kernel arms on the held-out pair graph."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.linalg import solve
from threadpoolctl import threadpool_limits


def inputs(atr, parpi):
    all_y = pd.read_csv(atr/'evidence/all_targets_FOR_SCORING.csv')
    dfs = []
    for path in sorted((atr/'engine/fits').glob('*/predictions.csv.gz')):
        frame = pd.read_csv(path)
        rep = frame.target_rep.unique().item()
        y = all_y[['row_id','pair_id','hgnc_a','hgnc_b',f'rep{rep}_target']]
        frame = frame.merge(y,validate='one_to_one')
        assert len(frame) == 3150
        dfs.append(frame.rename(columns={'repeat':'partition','pred_independent':'pred_ind',f'rep{rep}_target':'observed'}))
    atr_rows = pd.concat(dfs)
    assert len(atr_rows) == 63000
    yield 'ATR', atr_rows
    rows = pd.read_csv(parpi/'observed/results/pair_ledger.csv.gz').assign(partition=0).rename(columns={'rep':'input_rep'})
    for year,frame in rows.groupby('year'):
        yield f'PARPi {year}',frame

def make_panel(rows):
    arrays={}
    endpoint=None
    for (direction,partition),g in rows.groupby(['input_rep','partition']):
        g=g.sort_values('pair_id')
        local=g[['hgnc_a','hgnc_b']].to_numpy()
        if endpoint is None:
            endpoint=local
        assert np.array_equal(endpoint,local)
        assert g.pair_id.is_unique and (local[:,0]!=local[:,1]).all()
        y=g.observed.to_numpy()
        arrays[direction,partition]=np.column_stack([y-g.pred_ind.to_numpy(),y-g.pred_sync.to_numpy(),y])
    return endpoint, arrays


def metrics(pairs, vectors, skip=None):
    keep=(pairs!=skip).all(axis=1) if skip is not None else np.ones(len(pairs),dtype=bool)
    n=keep.sum()
    genes,ij=np.unique(pairs[keep],return_inverse=True)
    z=sparse.csr_matrix((np.ones(2*n),(np.repeat(np.arange(n),2),ij.ravel())),shape=(n,len(genes)))
    y=np.hstack(list(vectors.values()))[keep]
    g=(z.T@z).toarray()
    beta=solve(g,z.T@y,assume_a='pos')
    pp=z@beta
    qq=y-pp
    pm=np.mean(pp**2,axis=0)
    qm=np.mean(qq**2,axis=0)
    full=np.mean(y**2,axis=0)
    assert np.max(np.abs(pm+qm-full))<1e-12
    assert np.max(np.abs(z.T@qq))<1e-9
    entries=[]
    for k,(direction,partition) in enumerate(vectors):
        i=3*k
        entries.append(dict(input_rep=direction,partition=partition,n=int(n),n_genes=len(genes),total_ind=full[i],
            total_sync=full[i+1],parent_ind=pm[i],parent_sync=pm[i+1],combination_ind=qm[i],
            combination_sync=qm[i+1],combination_null=qm[i+2]))
    agg=pd.DataFrame(entries).drop(columns='partition').groupby('input_rep').mean()
    for part in ['total','parent','combination']:
        agg[part+'_gain']=agg[part+'_ind']-agg[part+'_sync']
    agg['combination_share']=agg.combination_gain/agg.total_gain
    agg['sync_deviation_skill_vs_zero']=1-agg.combination_sync/agg.combination_null
    agg['ind_deviation_skill_vs_zero']=1-agg.combination_ind/agg.combination_null
    return agg.reset_index()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--atr-root',required=True,type=Path)
    parser.add_argument('--parpi-root',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    observed=[]
    delete_one=[]
    with threadpool_limits(limits=1):
        for name,frame in inputs(args.atr_root,args.parpi_root):
            pairs,ys=make_panel(frame)
            main=metrics(pairs,ys).assign(panel=name)
            observed.append(main)
            for gene in np.unique(pairs):
                delete_one.append(metrics(pairs,ys,skip=gene).assign(panel=name,excluded=gene))
    base=pd.concat(observed,ignore_index=True)
    single=pd.concat(delete_one,ignore_index=True)
    ranges=single.groupby(['panel','input_rep']).agg(
        combination_gain_loo_min=('combination_gain','min'),combination_gain_loo_max=('combination_gain','max'),
        parent_gain_loo_min=('parent_gain','min'),parent_gain_loo_max=('parent_gain','max'),
        total_gain_loo_min=('total_gain','min'),total_gain_loo_max=('total_gain','max'),
        gene_deletions=('excluded','size')).reset_index()
    base=base.merge(ranges,validate='one_to_one')
    base.to_csv(args.out/'components.csv',index=False)
    single[['panel','input_rep','excluded','total_gain','parent_gain','combination_gain']].to_csv(
        args.out/'leave_one_gene.csv',index=False)
    print(base[['panel','input_rep','parent_gain','combination_gain','combination_share','sync_deviation_skill_vs_zero',
        'combination_gain_loo_min','combination_gain_loo_max','parent_gain_loo_min','parent_gain_loo_max']].to_string(index=False))

if __name__=='__main__':
    main()
