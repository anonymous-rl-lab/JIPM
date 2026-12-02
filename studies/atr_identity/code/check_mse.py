"""Check v46 prediction joins, both empirical MSEs and group residuals using sparse LSQR."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import lsqr
import json

def calculate(native,observed):
    frames = [pd.read_csv(p,float_precision='round_trip') for p in sorted(native.glob('*/predictions.csv.gz'))]
    if len(frames)!=20:
        raise ValueError(f'{native} has {len(frames)} runs')
    x=pd.concat(frames,ignore_index=True).rename(columns={'repeat':'partition'})
    key=['row_id','pair_id','partition','fold','input_rep','hgnc_a','hgnc_b']
    x=x.merge(observed[key+['observed']],on=key,validate='one_to_one')
    if len(x)!=63000:raise ValueError('Incomplete predicted/observed panel')
    rows=[]
    for (d,part),panel in x.groupby(['input_rep','partition']):
        n=len(panel); assert n==15750
        idx=pd.Index(sorted(set(panel.hgnc_a)|set(panel.hgnc_b)));assert len(idx)==178
        rows2=np.repeat(np.arange(n),2)
        cols=np.column_stack([idx.get_indexer(panel.hgnc_a),idx.get_indexer(panel.hgnc_b)]).ravel()
        H=csr_matrix((np.ones(2*n),(rows2,cols)),shape=(n,len(idx)))
        for arm in ['sync','independent']:
            e=panel.observed.to_numpy()-panel['pred_'+arm].to_numpy()
            bias=lsqr(H,e,atol=1e-13,btol=1e-13)[0]
            rows.append([d,arm,(e**2).mean(),((e-H@bias)**2).mean()])
    return pd.DataFrame(rows,columns=['input_rep','arm','total','combination']).groupby(['input_rep','arm']).mean()

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--main',type=Path,required=True);ap.add_argument('--observed',type=Path,required=True)
    ap.add_argument('--real',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--perms',type=Path,required=True);args=ap.parse_args()
    observed=pd.read_csv(args.observed,float_precision='round_trip'); primary=pd.read_csv(args.main,sep='\t').set_index(['mapping','input_rep','component'])
    diffs=[]
    for name,path in [('real',args.real),*[(f'perm{i:02}',args.perms/f'perm{i:02}') for i in range(1,6)]]:
        independent=calculate(path,observed)
        for (d,arm), row in independent.iterrows():
            for component,myval in row.items():
                val=primary.loc[(name,d,component),'mse_' + ('synchronous' if arm=='sync' else 'independent')]
                diffs.append(abs(float(myval)-float(val)))
    out=dict(linear_solver='sparse LSQR, atol=btol=1e-13',mse_values=len(diffs),max_abs_gap=max(diffs),all_match=bool(max(diffs)<1e-12))
    args.output.write_text(json.dumps(out,indent=2)+'\n');print(out);assert out['all_match']
