"""Evaluate the original PaD kernel in independent query blocks to reduce peak memory."""
import numpy as np
from scipy.spatial.distance import cdist, pdist


def representation(first, swapped, reference, landmark, fitting, width):
    median = max(float(np.median(pdist(np.r_[first[reference],swapped[reference]],'sqeuclidean'))),1e-8)
    diagonal = (np.sum((first-swapped)**2,axis=1)/median).astype(np.float32)
    fit_diagonal = np.exp(-width*diagonal[fitting])
    return first,swapped,first[landmark],median,width,fit_diagonal


def block_exponentials(representation, rows):
    first,swapped,land,median,width,_ = representation
    def exp_distance(x):
        distance = (cdist(x[rows],land,'sqeuclidean')/median).astype(np.float32)
        return np.exp(-width*distance)
    return exp_distance(first), exp_distance(swapped)


def pad_features(bank, config):
    from atr_core import nystrom
    if config['family'] != 'PaD':
        raise ValueError('ATR shared-parent fit requires the published PaD kernel')
    size=int(config['m'])
    land=bank.land[:size]
    e=representation(*bank.E(int(config['pca'])), bank.ref, land, bank.fit_indices, float(config['we']))
    d=representation(bank.d, bank.ds, bank.ref, land, bank.fit_indices, float(config['wd']))
    ex=e[-1]; dx=d[-1]
    en=float(np.mean(.5*(1+ex))); dn=float(np.mean(.5*(1+dx)))
    jn=float(np.mean(.5*(1+ex*dx)))
    K=np.empty((len(bank.rows),size),dtype=np.float32)
    rho,t = config['rho'],config['t']
    for start in range(0,len(K),256):
        rows=slice(start,min(start+256,len(K)))
        ec,es=block_exponentials(e,rows)
        dc,ds=block_exponentials(d,rows)
        ke=.5*(ec+es)/en
        kd=.5*(dc+ds)/dn
        kj=.5*(ec*dc+es*ds)/jn
        K[rows]=(1-rho)*(t*ke+(1-t)*kd)+rho*kj
    return nystrom(K,land)[0]
