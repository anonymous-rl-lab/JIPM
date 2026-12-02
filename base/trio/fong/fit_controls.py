"""Refit the selected control models against original normalized Fong training data."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
PAIR = ['gene_a', 'gene_b']
ENDS = ['Gal15', 'Anti15']
EARLY = ['Glc15', 'Gal3', 'Anti3']


def separate_endpoints(early, training, folds, rna):
    """The fixed end_many_full_add_5 fit from the original n10_direct/direct.py."""
    sys.path.insert(0, str(HERE/'model'))
    from freeze import lookup
    from predict import parent_values

    f = folds.sort_values(PAIR).reset_index(drop=True)
    sorted_early = early.sort_values(PAIR+['batch'])
    g = f[PAIR].to_numpy()
    assert f[PAIR].equals(sorted_early.drop_duplicates(PAIR)[PAIR].reset_index(drop=True))
    fields = [a+'_'+b for a in EARLY for b in ['a','b','ab']]
    x = sorted_early[fields].to_numpy().reshape(len(f),2,len(EARLY),3)
    y = sorted_early[PAIR+['batch']].merge(training,how='left',validate='one_to_one')
    late_fields = [a+'_'+b for a in ENDS for b in ['a','b','ab']]
    y = y[late_fields].to_numpy().reshape(len(f),2,2,3)
    fit_idx = np.flatnonzero(f.fold>=2)
    test_idx = np.flatnonzero(f.fold<2)
    assert np.isnan(y[test_idx]).all() and np.isfinite(y[fit_idx]).all()
    genes, index = np.unique(g,return_inverse=True)
    index = index.reshape(-1,2)
    seen, counts = np.unique(index[fit_idx],return_counts=True)
    known = seen[counts>=3]
    arms = []
    for side in range(2):
        rows = np.flatnonzero(np.isin(index[:,side],known))
        arms.append(csr_matrix((np.ones(len(rows)),(rows,index[rows,side])),shape=(len(f),len(genes))))
    node = arms[0]+arms[1]
    lookup_rna = {s:i for i,s in enumerate(rna['symbols'])}
    r = rna['X'][[lookup_rna[g] for g in genes]].astype(float)
    r = r[:,np.isfinite(r[seen]).any(0)]
    r = np.where(np.isfinite(r),r,np.nanmedian(r[seen],axis=0))
    z = PCA(n_components=min(6,len(seen)-1),random_state=91).fit(r[seen]).transform(r)
    gene_rna = np.c_[z[index].mean(1),np.abs(z[index][:,0]-z[index][:,1])]

    def cov(v):
        return np.c_[v[:,:,2],v[:,:,:2].min(2),v[:,:,:2].max(2),v[:,:,:2].mean(2)-v[:,:,2]]

    pieces = []
    for j in range(2):
        own = x[:,j]
        pp = np.zeros((len(g),2,2))
        degree = np.zeros((len(g),2))
        subsets = [(fit_idx[tr],fit_idx[te]) for tr,te in KFold(5,shuffle=True,random_state=1031).split(fit_idx)]
        for train, query in [*subsets,(fit_idx,test_idx)]:
            trained = lookup(own[train],g[train],y[train,j])
            pp[query],degree[query] = parent_values(g[query],own[query],trained)
        pred = f.iloc[test_idx][PAIR+['fold']].assign(source=2-j,target=j+1,model='end_all_best')
        for w,end in enumerate(ENDS):
            mids = pp[:,w].mean(1)
            order = pp[:,w,1]-pp[:,w,0]
            sig = np.c_[pp[:,w].min(1),pp[:,w].max(1),np.log1p(np.sort(degree))]
            features = np.c_[sig,cov(own),cov(x.mean(1)),gene_rna]
            scaled = StandardScaler().fit(features[fit_idx]).transform(features)
            design = hstack([csr_matrix(scaled),node],format='csr')
            fit = Ridge(alpha=5,solver='lsqr',tol=2e-6).fit(design[fit_idx],y[fit_idx,j,w,2]-mids[fit_idx])
            pred[end] = -order[test_idx]*fit.predict(design[test_idx])
        pieces.append(pred[pred.fold.eq(0)])
    return pd.concat(pieces,ignore_index=True)


def controls(data):
    import json
    sys.path.insert(0,str(HERE/'controls/next9_engine'))
    from engine import predict

    early = pd.read_csv(data/'early.csv.gz')
    train = pd.read_csv(data/'late_train.csv.gz')
    folds = pd.read_csv(data/'folds.csv')
    meta = json.loads((data/'metadata.json').read_text())
    with np.load(data/'rna.npz',allow_pickle=False) as rna:
        original, _ = predict(early,train,folds,rna,meta['cycles'],'fong2024','confirm',0)
        mp = {'strongest_simple':'tm_legacy_simple','strongest_additive':'tm_legacy_add'}
        selected = original[original.model.isin(mp)].copy()
        selected['model'] = selected.model.map(mp)
        selected[['source','target']] = selected[['target','source']].to_numpy()
        independent = separate_endpoints(early,train,folds,rna)
    cols = PAIR+['source','target','model']+ENDS
    return pd.concat([selected[cols],independent[cols]],ignore_index=True)
