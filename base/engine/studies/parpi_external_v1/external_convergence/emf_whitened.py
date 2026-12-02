"""Numerical continuation of the unchanged EMF objective in whitened factors.

K=L L.T, F=U L.T, U=solve(L,F.T).T; its factor penalty is ||U||^2.
This changes optimizer coordinates/trajectory, not the model or objective.
Each warm start is fit freshly on the exact current fitting mask, never on a
larger train+development set during inner-development selection.
"""

import hashlib
import time
import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import minimize
from external_models.emf_numpy import fit_emf, _precision, _unpack, emf_objective_and_gradient
from external_models.result import FrozenMatrixCompletion, training_matrix


def whitened_objective_and_gradient(theta, *, target, mask, rank, chol_row,
                                    chol_col, lambda_reg, lambda_bias, use_bias=True):
    n = mask.shape[0]
    u, v, br, bc = _unpack(np.asarray(theta), rank, n, use_bias)
    f = u if chol_row is None else u @ chol_row.T
    h = v if chol_col is None else v @ chol_col.T
    pred = f.T @ h
    if use_bias:
        pred += br[:, None] + bc[None, :]
    e = np.zeros((n, n))
    e[mask] = pred[mask] - np.asarray(target)[mask]
    loss = 0.5*np.sum(e[mask]**2) + 0.5*lambda_reg*(np.sum(u*u)+np.sum(v*v))
    gf = h @ e.T
    gh = f @ e
    gu = gf if chol_row is None else gf @ chol_row
    gv = gh if chol_col is None else gh @ chol_col
    gu += lambda_reg*u
    gv += lambda_reg*v
    gradient = [gu.ravel(), gv.ravel()]
    if use_bias:
        loss += 0.5*lambda_bias*(np.sum(br*br)+np.sum(bc*bc))
        gradient.extend([e.sum(axis=1)+lambda_bias*br, e.sum(axis=0)+lambda_bias*bc])
    return float(loss), np.concatenate(gradient)


def fit_emf_converged(train_matrix, *, rank=12, lambda_reg=1., kernel=None,
                      seed=20261128, baseline_maxiter=300, maxiter=5000,
                      lambda_bias=None, use_bias=True, column_kernel=None,
                      observed_mask=None, ftol=1e-13, gtol=1e-7):
    start = time.perf_counter()
    x, mask, digest = training_matrix(train_matrix, observed_mask)
    if lambda_bias is None:
        lambda_bias = lambda_reg
    # Reproduce the v1 numerical path on this fitting mask. This intentionally
    # does NOT load a previous final model that may have seen development labels.
    warm = fit_emf(x, rank=rank, lambda_reg=lambda_reg, kernel=kernel, seed=seed,
                   maxiter=baseline_maxiter, lambda_bias=lambda_bias, use_bias=use_bias,
                   column_kernel=column_kernel, ftol=1e-9, gtol=1e-6)
    assert digest == warm.diagnostics["training_data_sha256"]
    c = warm.coefficients
    center, scale = float(c["center"]), float(c["scale"])
    z = np.full_like(x, np.nan)
    z[mask] = (x[mask]-center)/scale
    lf = None if kernel is None else cholesky(np.asarray(kernel), lower=True)
    lh = None if column_kernel is None else cholesky(np.asarray(column_kernel), lower=True)
    u0 = c["F"].copy() if lf is None else solve_triangular(lf, c["F"].T, lower=True).T
    v0 = c["H"].copy() if lh is None else solve_triangular(lh, c["H"].T, lower=True).T
    pieces = [u0.ravel(), v0.ravel()]
    if use_bias:
        pieces.extend([c["row_bias"], c["col_bias"]])
    theta0 = np.concatenate(pieces)
    kwargs = dict(target=z, mask=mask, rank=rank, chol_row=lf, chol_col=lh,
                  lambda_reg=float(lambda_reg), lambda_bias=float(lambda_bias), use_bias=use_bias)
    latest = {}
    def objective(theta):
        loss, grad = whitened_objective_and_gradient(theta, **kwargs)
        latest.update(theta=np.array(theta, copy=True), loss=loss, grad=grad)
        return loss, grad
    initial_loss, initial_gradient = objective(theta0)
    tolerance = 1e-8*max(1., abs(warm.diagnostics["final_objective"]))
    if abs(initial_loss-warm.diagnostics["final_objective"]) > tolerance:
        raise AssertionError("Warm-start objective changed under whitening.")
    initial_f = u0 if lf is None else u0 @ lf.T
    initial_h = v0 if lh is None else v0 @ lh.T
    warm_pred_error = float(np.max(np.abs(initial_f.T @ initial_h - c["F"].T @ c["H"])))
    if warm_pred_error > 1e-9:
        raise AssertionError("Warm-start prediction changed under whitening.")
    history = [(initial_loss, float(np.max(np.abs(initial_gradient))))]
    def callback(theta):
        if not np.array_equal(theta, latest["theta"]):
            objective(theta)
        history.append((float(latest["loss"]), float(np.max(np.abs(latest["grad"])))))
    result = minimize(objective, theta0, jac=True, method="L-BFGS-B", callback=callback,
                      options=dict(maxiter=int(maxiter), ftol=float(ftol), gtol=float(gtol),
                                   maxls=50, maxcor=10))
    if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
        raise FloatingPointError("Whitened continuation returned non-finite parameters.")
    u, v, br, bc = _unpack(result.x, rank, x.shape[0], use_bias)
    f = u if lf is None else u @ lf.T
    h = v if lh is None else v @ lh.T
    canonical_parts = [f.ravel(), h.ravel()]
    if use_bias:
        canonical_parts.extend([br,bc])
    canonical_loss, canonical_gradient = emf_objective_and_gradient(
        np.concatenate(canonical_parts), target=z, mask=mask, rank=rank,
        precision_row=_precision(kernel,len(x)), precision_col=_precision(column_kernel,len(x)),
        lambda_reg=lambda_reg,lambda_bias=lambda_bias,use_bias=use_bias)
    if not np.isclose(canonical_loss,result.fun,rtol=1e-8,atol=1e-8):
        raise AssertionError("Whitened and canonical final objectives disagree.")
    previous = history[-2][0] if len(history)>1 else history[-1][0]
    current = float(result.fun)
    signed_delta = current-previous
    relative_delta = abs(signed_delta)/max(1.,abs(previous),abs(current))
    coeff = dict(F=f,H=h,center=center,scale=scale)
    if use_bias:
        coeff.update(row_bias=br,col_bias=bc)
    diagnostics = dict(warm.diagnostics)
    diagnostics.update(
        method="EMF identical-objective whitened continuation, pre-test numerical amendment 01",
        optimizer="SciPy L-BFGS-B; warm canonical coordinates then whitened U/V coordinates",
        warmstart_diagnostics=dict(warm.diagnostics),
        warmstart_mask_sha256=digest, warmstart_recomputed_on_current_mask=True,
        warmstart_iterations=int(warm.diagnostics["iterations"]),
        baseline_maxiter=int(baseline_maxiter), maxiter=int(maxiter),
        ftol=float(ftol), gtol=float(gtol), initial_objective=float(initial_loss),
        final_objective=current, canonical_final_objective=float(canonical_loss),
        warmstart_to_final_objective_decrease=float(initial_loss-current),
        warmstart_whitening_prediction_max_abs=warm_pred_error,
        warmstart_whitening_objective_abs_difference=abs(initial_loss-warm.diagnostics["final_objective"]),
        success=bool(result.success),status=int(result.status),message=str(result.message),
        iterations=int(result.nit),function_evaluations=int(result.nfev),
        gradient_coordinate_system="whitened U/V and unchanged biases; canonical gradient also reported",
        gradient_inf_norm=float(np.max(np.abs(result.jac))),
        whitened_gradient_inf_norm=float(np.max(np.abs(result.jac))),
        canonical_gradient_inf_norm=float(np.max(np.abs(canonical_gradient))),
        whitened_gradient_tolerance_satisfied=bool(np.max(np.abs(result.jac))<=gtol),
        last_objective_signed_delta=float(signed_delta),last_objective_relative_delta=float(relative_delta),
        objective_history_tail=[dict(objective=a,whitened_gradient_inf_norm=b) for a,b in history[-20:]],
        objective_trace_sha256=hashlib.sha256(np.asarray(history,dtype="<f8").tobytes()).hexdigest(),
        objective_trace_length=len(history),runtime_seconds=time.perf_counter()-start,
        numerical_amendment="01; fixed grid and seed, no test labels or scores accessed",
    )
    return FrozenMatrixCompletion.create(coeff,diagnostics)
