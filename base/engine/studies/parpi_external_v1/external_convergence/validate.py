"""Synthetic checks for exactly equivalent whitening and warm starts."""
import json
from pathlib import Path
import numpy as np
from scipy.linalg import cholesky,solve_triangular
from external_models.emf_numpy import emf_objective_and_gradient
from external_models.validate_cpu import synthetic
from .emf_whitened import whitened_objective_and_gradient,fit_emf_converged


def main():
    x,_,mask,_,kernel=synthetic(n=9)
    n,r=9,3
    rng=np.random.RandomState(80)
    L=cholesky(kernel,lower=True)
    f,h=rng.normal(size=(r,n)),rng.normal(size=(r,n))
    br,bc=rng.normal(size=n),rng.normal(size=n)
    u=solve_triangular(L,f.T,lower=True).T
    theta=np.r_[u.ravel(),h.ravel(),br,bc]
    original=np.r_[f.ravel(),h.ravel(),br,bc]
    white_args=dict(target=x,mask=mask,rank=r,chol_row=L,chol_col=None,lambda_reg=.3,lambda_bias=.1)
    old_args=dict(target=x,mask=mask,rank=r,precision_row=np.linalg.inv(kernel),precision_col=np.eye(n),lambda_reg=.3,lambda_bias=.1)
    loss,gradient=whitened_objective_and_gradient(theta,**white_args)
    old_loss,old_gradient=emf_objective_and_gradient(original,**old_args)
    expected_gradient=old_gradient.copy()
    expected_gradient[:r*n]=(old_gradient[:r*n].reshape(r,n)@L).ravel()
    assert np.allclose(gradient,expected_gradient,rtol=1e-12,atol=1e-12)
    assert abs(loss-old_loss)<1e-10
    assert np.max(np.abs((u@L.T).T@h-f.T@h))<1e-12
    numerical=np.empty_like(theta)
    for k in range(len(theta)):
        delta=np.zeros_like(theta);delta[k]=1e-6
        numerical[k]=(whitened_objective_and_gradient(theta+delta,**white_args)[0]
                      -whitened_objective_and_gradient(theta-delta,**white_args)[0])/(2e-6)
    error=float(np.max(np.abs(numerical-gradient)))
    assert error<2e-6
    poison=x.copy();poison[~mask]=1e150
    other=whitened_objective_and_gradient(theta,**dict(white_args,target=poison))
    assert loss==other[0] and np.array_equal(gradient,other[1])
    fitted=fit_emf_converged(x,rank=3,lambda_reg=.3,kernel=kernel,
                            baseline_maxiter=40,maxiter=5000,seed=20261128)
    d=dict(fitted.diagnostics)
    assert d['final_objective']<=d['initial_objective']+1e-10
    assert np.array_equal(fitted.predict_matrix(),fitted.imputed)
    report=dict(scope='synthetic data only; no real experiment files opened',
                objective_equivalence_abs_difference=abs(loss-old_loss),
                chain_rule_gradient_max_abs_difference=float(np.max(np.abs(gradient-expected_gradient))),
                finite_difference_max_abs_error=error,hidden_label_invariance=True,
                warmstart_prediction_error=d['warmstart_whitening_prediction_max_abs'],
                warmstart_objective_error=d['warmstart_whitening_objective_abs_difference'],
                continuation_initial_objective=d['initial_objective'],continuation_final_objective=d['final_objective'],
                iterations=d['iterations'],success=d['success'],message=d['message'],
                whitened_gradient_inf_norm=d['whitened_gradient_inf_norm'],
                canonical_gradient_inf_norm=d['canonical_gradient_inf_norm'],
                last_objective_relative_delta=d['last_objective_relative_delta'],all_checks_passed=True)
    Path(__file__).with_name('validation_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
