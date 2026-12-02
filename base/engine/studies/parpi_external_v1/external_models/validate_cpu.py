"""Synthetic-only numerical/provenance checks; never reads experiment data."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
import numpy as np
from . import fit_emf, fit_ngmc, FrozenMatrixCompletion, emf_objective_and_gradient
from ._ngmc_upstream import _NGMC
from .ngmc_adapter import _networks


def synthetic(n=12, seed=118):
    rng = np.random.RandomState(seed)
    a = rng.normal(size=(n, 3))
    truth = a @ np.diag([0.9, -0.6, 0.3]) @ a.T
    truth += (rng.normal(size=(n, 1)) + rng.normal(size=(1, n))) * 0.1
    truth = (truth + truth.T) / 2
    mask = rng.rand(n, n) < 0.70
    mask = np.triu(mask, 1)
    mask |= mask.T
    # Ensure at least a spanning cycle of observed pairs.
    for i in range(n):
        j = (i+1) % n
        mask[i, j] = mask[j, i] = True
    train = np.where(mask, truth, np.nan)
    distance = np.sum((a[:, None, :] - a[None, :, :])**2, axis=2)
    network = np.exp(-distance / max(np.median(distance[distance > 0]), 1e-8))
    np.fill_diagonal(network, 0)
    laplacian = np.diag(network.sum(axis=1)) - network
    kernel = np.linalg.inv(np.eye(n) + laplacian / max(n, 1))
    return train, truth, mask, network, kernel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--output", default=str(Path(__file__).with_name("validation_report.json")))
    args = parser.parse_args()
    report = {"scope": "synthetic implementation verification only; no real-data files read", "checks": {}}
    rng = np.random.RandomState(541)
    x, truth, mask, network, kernel = synthetic(n=7)
    n, rank = 7, 3
    for use_bias in (False, True):
        theta = rng.normal(size=2*rank*n + (2*n if use_bias else 0))
        kwargs = dict(target=x, mask=mask, rank=rank,
                      precision_row=np.linalg.inv(kernel), precision_col=np.eye(n),
                      lambda_reg=0.37, lambda_bias=0.21, use_bias=use_bias)
        val, analytic = emf_objective_and_gradient(theta, **kwargs)
        # Central differences reduce the expected numerical error.
        numerical = np.empty_like(theta)
        epsilon = 1e-6
        for k in range(theta.size):
            delta = np.zeros_like(theta)
            delta[k] = epsilon
            numerical[k] = (emf_objective_and_gradient(theta+delta, **kwargs)[0]
                            - emf_objective_and_gradient(theta-delta, **kwargs)[0]) / (2*epsilon)
        max_error = float(np.max(np.abs(numerical-analytic)))
        relative = float(np.linalg.norm(numerical-analytic) / max(1., np.linalg.norm(analytic)))
        assert max_error < 2e-6 and relative < 2e-7, (max_error, relative)
        # Hidden values of a target array cannot contribute to loss or gradient.
        poison = np.array(x, copy=True)
        poison[~mask] = 1e200
        other = emf_objective_and_gradient(theta, **dict(kwargs, target=poison))
        assert val == other[0] and np.array_equal(analytic, other[1])
        report["checks"][f"gradient_bias_{use_bias}"] = {"max_abs_error": max_error, "relative_l2_error": relative}

    x, truth, mask, network, kernel = synthetic(n=12)
    poison = truth.copy()
    poison[~mask] = -1e100
    e1 = fit_emf(x, rank=3, lambda_reg=0.2, kernel=kernel, seed=20261128, maxiter=80)
    e2 = fit_emf(poison, observed_mask=mask, rank=3, lambda_reg=0.2, kernel=kernel, seed=20261128, maxiter=80)
    assert np.array_equal(e1.imputed, e2.imputed)
    assert e1.diagnostics["training_data_sha256"] == e2.diagnostics["training_data_sha256"]
    m1 = fit_ngmc(x, rank=3, networks=network, seed=20261128, maxiter=25)
    m2 = fit_ngmc(np.ma.masked_array(poison, mask=~mask), rank=3, networks=network, seed=20261128, maxiter=25)
    assert np.array_equal(m1.imputed, m2.imputed)
    assert m1.diagnostics["training_data_sha256"] == m2.diagnostics["training_data_sha256"]
    report["checks"]["masked_backing_values_invariant"] = True

    minimum, span = x[mask].min(), np.ptp(x[mask])
    scaled = np.full_like(x, np.nan)
    scaled[mask] = (x[mask]-minimum)/span
    direct = _NGMC(scaled, c=3, P=_networks(network, len(x), "row"),
                   lambda_u=0.01, lambda_v=0.01, lambda_p=0.01,
                   alpha=0.05, alpha_p=0.001, max_iter=25)
    np.random.seed(20261128)
    direct.fit(verbose=False)
    expected = direct.imputed()*span + minimum
    expected = (expected + expected.T)/2
    max_diff = float(np.max(np.abs(m1.imputed - expected)))
    assert max_diff < 1e-14
    report["checks"]["ngmc_wrapper_matches_upstream_core_max_abs_diff"] = max_diff

    for fitted in (e1, m1):
        assert np.array_equal(fitted.predict_matrix(), fitted.imputed)
        assert np.array_equal(fitted.imputed, fitted.imputed.T)
        assert not fitted.imputed.flags.writeable
        assert all(not v.flags.writeable for v in fitted.coefficients.values())
        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp)/"model"
            fitted.save(prefix)
            loaded = FrozenMatrixCompletion.load(prefix)
            assert np.array_equal(loaded.imputed, fitted.imputed)
    report["checks"]["frozen_coefficients_and_serialization_exact"] = True
    invalid = x.copy()
    i, j = np.argwhere(np.triu(mask, 1))[0]
    invalid[i,j] = np.nan
    for f in (fit_emf, fit_ngmc):
        try:
            f(invalid, rank=3, maxiter=1)
        except ValueError:
            pass
        else:
            raise AssertionError("Asymmetric pair mask was accepted")
    report["checks"]["asymmetric_mask_rejected"] = True

    root = Path(__file__).resolve().parent.parent
    original = (root/"external_sources/emf/src/ngmc.py").read_text()
    original = original[original.index("class _NGMC(object):"):].rstrip("\n")
    vendored = (Path(__file__).parent/"_ngmc_upstream.py").read_text()
    vendored = vendored[vendored.index("class _NGMC(object):"):].rstrip("\n")
    assert original == vendored
    report["checks"]["unchanged_ngmc_class_sha256"] = hashlib.sha256(original.encode()).hexdigest()

    if args.benchmark:
        x, truth, mask, network, kernel = synthetic(n=178, seed=286)
        rows = []
        for rank in (8, 64):
            for name, k in (("EMF-b", None), ("K-EMF-b", kernel)):
                fitted = fit_emf(x, rank=rank, lambda_reg=1., kernel=k,
                                 seed=20261128, maxiter=300)
                rows.append({"model": name, "rank": rank,
                             "runtime_seconds": fitted.diagnostics["runtime_seconds"],
                             "iterations": fitted.diagnostics["iterations"],
                             "success": fitted.diagnostics["success"],
                             "gradient_inf_norm": fitted.diagnostics["gradient_inf_norm"]})
        for rank in (12, 60):
            fitted = fit_ngmc(x, rank=rank, networks=network, seed=20261128, maxiter=300)
            rows.append({"model": "NG-MC", "rank": rank,
                         "runtime_seconds": fitted.diagnostics["runtime_seconds"],
                         "iterations": fitted.diagnostics["iterations"],
                         "stopped_on_training_increase": fitted.diagnostics["stopped_on_training_increase"]})
        report["synthetic_N178_timings"] = rows
    report["all_checks_passed"] = True
    report["numpy_version"] = np.__version__
    import scipy
    report["scipy_version"] = scipy.__version__
    Path(args.output).write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
