"""Observed-only wrapper around the unchanged released Python 3 NG-MC core.

Core provenance: lrgr/EMF/src/ngmc.py, commit f7a144812a2446a09b08a6a4b3abf624205b28e0;
it explicitly derives from mims-harvard/ngmc (originally marinkaz/ngmc),
commit 0ac02cdac02ee66a763f67d66159cbcba0254dab, GPL-3.0-or-later.
The core update equations and stopping rule are not changed here.
"""

import time
import hashlib
import numpy as np
from scipy.special import expit
from ._ngmc_upstream import _NGMC
from .result import FrozenMatrixCompletion, training_matrix


def _networks(values, n, normalization):
    if values is None:
        return None
    p = np.asarray(values, dtype=np.float64)
    if p.ndim == 2:
        p = p[None, :, :]
    if p.ndim != 3 or p.shape[1:] != (n, n) or len(p) == 0:
        raise ValueError("Network(s) must have shape (N,N) or (networks,N,N).")
    if not np.all(np.isfinite(p)) or np.any(p < 0):
        raise ValueError("NG-MC networks must be finite and nonnegative.")
    p = p.copy()
    if normalization == "row":
        denom = p.sum(axis=2, keepdims=True)
    elif normalization == "column":
        denom = p.sum(axis=1, keepdims=True)
    elif normalization == "none":
        return p
    else:
        raise ValueError("Network normalization must be row, column, or none.")
    np.divide(p, denom, out=p, where=denom > 0)
    return p


def fit_ngmc(train_matrix, *, rank=12, networks=None, seed=20261128, maxiter=300,
             lambda_reg=0.01, lambda_p=0.01, alpha=0.05, alpha_p=0.001,
             burnout=0, lr_decay=1.0, network_normalization="row", observed_mask=None):
    """Fit released NG-MC with train-only min/max and paper row-normalization.

    network_normalization='column' reproduces the EMF2020 helper's actual
    orientation; 'row' follows NG-MC2015 section 3.1. No network is inferred
    from outcome labels. Supplying networks=None is the network-free MC ablation.
    """
    start = time.perf_counter()
    x, mask, digest = training_matrix(train_matrix, observed_mask)
    n = x.shape[0]
    if not 0 < int(rank) < n or int(rank) != rank:
        raise ValueError("rank must be a positive integer smaller than N.")
    if maxiter <= 0 or min(lambda_reg, lambda_p, alpha, alpha_p) < 0:
        raise ValueError("Invalid iteration count or negative NG-MC hyperparameter.")
    if not np.isfinite([lambda_reg, lambda_p, alpha, alpha_p, lr_decay]).all():
        raise ValueError("NG-MC hyperparameters must be finite.")
    minimum = float(x[mask].min())
    maximum = float(x[mask].max())
    scale = maximum - minimum
    if scale == 0:
        raise ValueError("Released sigmoid NG-MC needs nonconstant training values.")
    z = np.full_like(x, np.nan)
    z[mask] = (x[mask] - minimum) / scale
    p = _networks(networks, n, network_normalization)
    initial_rng = np.random.RandomState(int(seed))
    initial_f = initial_rng.rand(int(rank), n)
    initial_h = initial_rng.rand(int(rank), n)
    initial_residual = expit(0.5 * (initial_f.T @ initial_h))[mask] - z[mask]
    initial_frobenius = float(np.sqrt(np.sum(initial_residual**2)))
    history = []
    def callback(model):
        residual = model.imputed()[mask] - z[mask]
        history.append(float(np.sqrt(np.sum(residual**2))))
    model = _NGMC(z, c=int(rank), P=p, lambda_u=float(lambda_reg), lambda_v=float(lambda_reg),
                  lambda_p=float(lambda_p), alpha=float(alpha), alpha_p=float(alpha_p),
                  max_iter=int(maxiter), burnout=int(burnout), lr_decay=float(lr_decay), callback=callback)
    # The unchanged upstream core uses NumPy's legacy global RNG. Restore its
    # caller's state after this synchronous fit; parallel workers must be processes.
    state = np.random.get_state()
    try:
        np.random.seed(int(seed))
        model.fit(verbose=False)
    finally:
        np.random.set_state(state)
    coeff = dict(F=model.F, H=model.H, center=minimum, scale=scale)
    if model.W is not None:
        coeff["network_weights"] = model.W
    if not all(np.all(np.isfinite(v)) for v in coeff.values()):
        raise FloatingPointError("Released NG-MC core produced non-finite parameters.")
    raw_prediction = model.imputed()
    if not np.all(np.isfinite(raw_prediction)):
        raise FloatingPointError("Released NG-MC core produced non-finite predictions.")
    stopped_on_increase = len(history) < maxiter and len(history) > 1 and history[-1] > history[-2]
    diagnostics = dict(
        method="NG-MC released Python3 core" if p is not None else "MC (NG-MC without a network)",
        paper_doi="10.1089/cmb.2014.0158", upstream_repository="https://github.com/mims-harvard/ngmc",
        upstream_commit="0ac02cdac02ee66a763f67d66159cbcba0254dab", upstream_license="GPL-3.0-or-later",
        python3_source_repository="https://github.com/lrgr/EMF", python3_source_path="src/ngmc.py",
        python3_source_commit="f7a144812a2446a09b08a6a4b3abf624205b28e0",
        rank=int(rank), seed=int(seed), maxiter=int(maxiter), lambda_reg=float(lambda_reg),
        lambda_p=float(lambda_p), alpha=float(alpha), alpha_p=float(alpha_p), burnout=int(burnout),
        lr_decay=float(lr_decay), network_count=0 if p is None else int(len(p)),
        network_normalization=network_normalization,
        normalized_network_sha256=None if p is None else hashlib.sha256(np.asarray(p, dtype="<f8").tobytes()).hexdigest(),
        link="sigmoid_half",
        normalization="observed training entries only; min/max; no held-out clipping",
        normalization_center=minimum, normalization_scale=scale, training_data_sha256=digest,
        observed_directed_entries=int(mask.sum()), observed_unordered_pairs=int(mask.sum()//2),
        iterations=len(history), training_frobenius_history=history,
        initial_training_frobenius=initial_frobenius,
        final_training_frobenius=float(history[-1]) if history else None,
        best_training_frobenius=float(min(history)) if history else None,
        finite_parameters=True,
        converged=False,
        convergence_note="Released code has no stationary-gradient convergence test; finite predictions do not establish convergence",
        stopped_on_training_increase=bool(stopped_on_increase),
        stopping_rule="unchanged upstream: stop on next iteration after reconstruction error increases; retain last iterate",
        runtime_seconds=time.perf_counter()-start,
        symmetrization="mean of model predictions in both orientations; no observed-value replacement",
    )
    return FrozenMatrixCompletion.create(coeff, diagnostics)
