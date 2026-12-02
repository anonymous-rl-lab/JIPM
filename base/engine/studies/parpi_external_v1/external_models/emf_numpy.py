"""EMF single-species objective port; not an identical TF1/Adam trajectory.

Upstream: Fan et al., Bioinformatics 2020, doi:10.1093/bioinformatics/btaa818.
https://github.com/lrgr/EMF @ f7a144812a2446a09b08a6a4b3abf624205b28e0.
Upstream is MIT licensed. Preserve ../external_sources/emf/LICENSE.

Canonical effective-regularization parameterization:
  L = 1/2 ||M*(F.T@H + br + bc - Z)||_F^2
      + lambda_reg/2 [tr(F Kf^-1 F.T) + tr(H Kh^-1 H.T)]
      + lambda_bias/2 (||br||^2 + ||bc||^2).
Kernels default to I; a supplied kernel regularizes F only, exactly as the
released single-species benchmark. A separate column_kernel is explicit.
The released KPMF_b code squares its lambda_f/h; see README for the exact map.
"""

import time
import hashlib
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from .result import FrozenMatrixCompletion, training_matrix

UPSTREAM_COMMIT = "f7a144812a2446a09b08a6a4b3abf624205b28e0"


def _precision(kernel, n):
    if kernel is None:
        return np.eye(n, dtype=np.float64)
    k = np.asarray(kernel, dtype=np.float64)
    if k.shape != (n, n) or not np.all(np.isfinite(k)):
        raise ValueError("Kernel must be a finite N by N matrix.")
    if not np.allclose(k, k.T, rtol=1e-11, atol=1e-12):
        raise ValueError("Kernel must be symmetric.")
    # No silent diagonal jitter or spectral truncation: the caller freezes it.
    try:
        p = cho_solve(cho_factor(k, lower=True, check_finite=False), np.eye(n), check_finite=False)
    except np.linalg.LinAlgError as e:
        raise ValueError("Kernel must be positive definite; freeze any jitter in the protocol.") from e
    return (p + p.T) / 2.0


def _unpack(theta, rank, n, use_bias):
    end = rank * n
    f = theta[:end].reshape(rank, n)
    h = theta[end:2*end].reshape(rank, n)
    if use_bias:
        br = theta[2*end:2*end+n]
        bc = theta[2*end+n:2*end+2*n]
    else:
        br = np.zeros(n)
        bc = np.zeros(n)
    return f, h, br, bc


def emf_objective_and_gradient(theta, *, target, mask, rank, precision_row,
                               precision_col, lambda_reg, lambda_bias, use_bias=True):
    """Analytical objective/gradient; target is read only at mask=True entries."""
    n = mask.shape[0]
    f, h, br, bc = _unpack(np.asarray(theta), rank, n, use_bias)
    pred = f.T @ h
    if use_bias:
        pred = pred + br[:, None] + bc[None, :]
    residual = np.zeros((n, n), dtype=np.float64)
    residual[mask] = pred[mask] - np.asarray(target)[mask]
    fp = f @ precision_row
    hp = h @ precision_col
    loss = 0.5 * np.sum(residual[mask]**2)
    loss += 0.5 * lambda_reg * (np.sum(fp * f) + np.sum(hp * h))
    gf = h @ residual.T + lambda_reg * fp
    gh = f @ residual + lambda_reg * hp
    gradients = [gf.ravel(), gh.ravel()]
    if use_bias:
        loss += 0.5 * lambda_bias * (np.sum(br**2) + np.sum(bc**2))
        gradients.extend([residual.sum(axis=1) + lambda_bias * br,
                          residual.sum(axis=0) + lambda_bias * bc])
    return float(loss), np.concatenate(gradients)


def fit_emf(train_matrix, *, rank=12, lambda_reg=1.0, kernel=None, seed=20261128,
            maxiter=300, lambda_bias=None, use_bias=True, column_kernel=None,
            observed_mask=None, ftol=1e-9, gtol=1e-6):
    """Fit a masked symmetric matrix and return full symmetric predictions.

    train_matrix must have hidden pairs and diagonal set to NaN; alternatively
    observed_mask may explicitly hide backing-array entries. No dev/test labels
    or outcome-derived network are accepted by this function.
    """
    start = time.perf_counter()
    x, mask, digest = training_matrix(train_matrix, observed_mask)
    n = x.shape[0]
    if not 0 < int(rank) < n or int(rank) != rank:
        raise ValueError("rank must be a positive integer smaller than N.")
    rank = int(rank)
    if lambda_bias is None:
        lambda_bias = lambda_reg
    if min(lambda_reg, lambda_bias) < 0 or not np.isfinite([lambda_reg, lambda_bias]).all():
        raise ValueError("Regularization weights must be finite and nonnegative.")
    if maxiter <= 0:
        raise ValueError("maxiter must be positive.")
    center = float(x[mask].mean())
    observed_std = float(x[mask].std())
    scale = observed_std if observed_std > 0 else 1.0
    z = np.full_like(x, np.nan)
    z[mask] = (x[mask] - center) / scale
    sf = _precision(kernel, n)
    sh = _precision(column_kernel, n)
    rng = np.random.RandomState(seed)
    # Same factor-initialization convention as released EMF code.
    f = rng.randn(rank, n)
    f /= np.max(f)
    h = rng.randn(rank, n)
    h /= np.max(h)
    pieces = [f.ravel(), h.ravel()]
    if use_bias:
        # Safe, explicitly documented replacement for upstream sum/NaN-count.
        # Zero is neutral after observed-only standardization.
        pieces.extend([np.zeros(n), np.zeros(n)])
    theta0 = np.concatenate(pieces)
    kwargs = dict(target=z, mask=mask, rank=rank, precision_row=sf,
                  precision_col=sh, lambda_reg=float(lambda_reg),
                  lambda_bias=float(lambda_bias), use_bias=use_bias)
    objective = lambda theta: emf_objective_and_gradient(theta, **kwargs)
    initial_loss = objective(theta0)[0]
    result = minimize(objective, theta0, jac=True, method="L-BFGS-B",
                      options={"maxiter": int(maxiter), "ftol": float(ftol),
                               "gtol": float(gtol), "maxls": 40, "maxcor": 10})
    if not np.all(np.isfinite(result.x)) or not np.isfinite(result.fun):
        raise FloatingPointError("EMF optimizer produced non-finite parameters.")
    f, h, br, bc = _unpack(result.x, rank, n, use_bias)
    coeff = dict(F=f, H=h, center=center, scale=scale)
    if use_bias:
        coeff.update(row_bias=br, col_bias=bc)
    if kernel is None and column_kernel is None:
        upstream_model = "PMF_b" if use_bias else "PMF"
        upstream_lambda = float(lambda_reg)
    else:
        upstream_model = "KPMF_b" if use_bias else "KPMF"
        upstream_lambda = float(np.sqrt(2.0 * lambda_reg) if use_bias else 2.0 * lambda_reg)
    diagnostics = dict(
        method="EMF NumPy/SciPy objective port", paper_doi="10.1093/bioinformatics/btaa818",
        upstream_repository="https://github.com/lrgr/EMF", upstream_commit=UPSTREAM_COMMIT,
        upstream_license="MIT", upstream_objective=upstream_model,
        effective_lambda_reg=float(lambda_reg), effective_lambda_bias=float(lambda_bias),
        equivalent_upstream_lambda_f=upstream_lambda, equivalent_upstream_lambda_h=upstream_lambda,
        equivalent_upstream_lambda_b=float(lambda_bias), kernel_row="identity" if kernel is None else "provided",
        kernel_col="identity" if column_kernel is None else "provided",
        kernel_row_sha256=None if kernel is None else hashlib.sha256(np.asarray(kernel, dtype="<f8").tobytes()).hexdigest(),
        kernel_col_sha256=None if column_kernel is None else hashlib.sha256(np.asarray(column_kernel, dtype="<f8").tobytes()).hexdigest(),
        rank=rank, seed=int(seed),
        maxiter=int(maxiter), optimizer="scipy.optimize.minimize:L-BFGS-B", link="identity",
        normalization="observed training entries only; population mean/std",
        normalization_center=center, normalization_scale=scale, training_data_sha256=digest,
        observed_directed_entries=int(mask.sum()), observed_unordered_pairs=int(mask.sum()//2),
        bias_initialization="zero (documented change from upstream NaN-count denominator)",
        initial_objective=float(initial_loss), final_objective=float(result.fun),
        success=bool(result.success), status=int(result.status), message=str(result.message),
        iterations=int(result.nit), function_evaluations=int(result.nfev),
        gradient_inf_norm=float(np.max(np.abs(result.jac))), runtime_seconds=time.perf_counter()-start,
        symmetrization="mean of model predictions in both orientations; no observed-value replacement",
    )
    return FrozenMatrixCompletion.create(coeff, diagnostics)
