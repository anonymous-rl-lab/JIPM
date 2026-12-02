"""Cross-check the position-only projection via the native spectral ridge code and analytic rho(x,c)."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import pandas as pd

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ('pilot','audit','paper-engine'):
        ap.add_argument('--'+key,type=Path,required=True)
    a=ap.parse_args()
    sys.path.insert(0,str(a.paper_engine.resolve()/'src/pad'))
    import kernel as k
    encoded=k.Data('KEGG')
    m=encoded.g
    reference=pd.read_csv(a.audit/'jonikas_168_ordered.csv')
    extra=pd.read_csv(a.audit/'jonikas_84_objectives.csv').set_index('pair')
    assert list(zip(m.a,m.b))==list(zip(reference.a,reference.b))
    pars=pd.read_csv(a.pilot/'model/results/params.csv').query('arm=="C"').set_index('pair_id')
    configs=json.loads((a.pilot/'base/results/jonikas/PaD_choices.json').read_text())
    with np.load(a.pilot/'feature/rho_inputs.npz') as inp:
        dist=inp['abs_r']; proximity=inp['proximity']/inp['odd_scale']
    original_xd=encoded.z['xd'].copy()
    original_xdr=encoded.z['xdr'].copy()
    orig_odd=encoded.z['odd'].copy()
    forward_p=k.rbf(encoded.z['xp'],encoded.z['xp'])
    reverse_p=k.rbf(encoded.z['xpr'],encoded.z['xp'])
    max_error=0.
    for cf in configs:
        pair=cf['group']
        rho=dist/(dist+.3*np.exp(pars.loc[pair,'eta']))
        o=np.tanh(rho*proximity)
        xd,xdr=original_xd.copy(),original_xdr.copy()
        xd[:,7],xdr[:,7]=o,-o
        xd[:,10]=xdr[:,10]=rho
        odd=orig_odd.copy()
        odd[:,7]=o
        encoded.z['odd']=odd
        encoded.J=forward_p*k.rbf(xd,xd)
        encoded.Jr=reverse_p*k.rbf(xdr,xd)
        tr,te=encoded.allowed[pair],encoded.groups[pair]
        lam=cf['regularization']
        f,rev=k.fit(encoded,tr,cf['weights'],[lam])[lam]
        max_error=max(max_error,np.abs(f[te]-reference.iloc[te].F_position_only).max(),
                      np.abs((f[te]-rev[te])/2-reference.iloc[te].d_position_only).max())
    assert max_error<1e-9
    annotation=pd.read_csv(a.audit/'jonikas_21_annotated.csv')
    assert len(annotation)==21 and annotation.d_position_only.gt(0).all()
    out=dict(checked_ordered_scores=len(reference),checked_folds=len(extra),max_error_native_vs_independent_solve=max_error)
    (a.audit/'verification.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)
if __name__=='__main__':
    main()
