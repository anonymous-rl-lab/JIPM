# Published GI baselines: runnable CPU adapters

These modules fit **continuous genetic-interaction (GI) matrices**. They are
external published methods, distinct from PaD's own components and from a
generic regressor presented as a biological method. No real ATR/PARPi outcomes
were used in developing or verifying this adapter. The included verification
uses generated synthetic matrices only.

## Sources and scientific scope

* **EMF**: Fan J, Li XC, Crovella M, Leiserson MDM. *Matrix (factorization)
  reloaded: flexible methods for imputing genetic interactions with cross-species
  and side information*. Bioinformatics 36(Suppl 2):i866-i874 (2020).
  DOI: <https://doi.org/10.1093/bioinformatics/btaa818>.
  Official implementation: <https://github.com/lrgr/EMF>, commit
  `f7a144812a2446a09b08a6a4b3abf624205b28e0`, MIT license.
* **NG-MC**: Zitnik M, Zupan B. *Data Imputation in Epistatic MAPs by
  Network-Guided Matrix Completion*. Journal of Computational Biology
  22(6):595-608 (2015). DOI: <https://doi.org/10.1089/cmb.2014.0158>.
  Official implementation: <https://github.com/mims-harvard/ngmc>, commit
  `0ac02cdac02ee66a763f67d66159cbcba0254dab`, GPL-3.0-or-later.
  The unchanged Python 3 `_NGMC` core used here was published in the EMF
  repository at the commit above; its class body is verified against that source.

Both original applications impute real-valued GI scores, with observed GI labels
from other gene pairs available at training time. Their published results are
not claims about human K562 endpoint counts. Use on the ATR/PARPi endpoint is an
explicit new-domain / endpoint adaptation. Defining a fixed natural-null
residual from single perturbations preserves the quantitative-interaction
prediction problem type, but does not make that residual identical to an E-MAP
S-score. No causal direction is predicted by these symmetric matrix models.

The source snapshots, licenses, Git blob checksums, and primary-paper copies are
under `../external_sources/{emf,ngmc}`. Paper PDFs need not be bundled in the
compact execution package. Do preserve the source manifests and licenses.

## Interface

```python
from external_models import fit_emf, fit_ngmc, FrozenMatrixCompletion

# X: square symmetric matrix; all held-out pairs and diagonal are NaN.
emf = fit_emf(X, rank=32, lambda_reg=0.1, kernel=K_rna,
              seed=20261128, maxiter=300)
ngmc = fit_ngmc(X, rank=60, networks=A_rna, lambda_reg=0.01,
                lambda_p=0.01, alpha=0.05, alpha_p=0.001,
                seed=20261128, maxiter=300)
prediction = emf.imputed  # read-only symmetric full model prediction
coefficients = emf.coefficients  # read-only arrays, including train-only scaler
diagnostics = emf.diagnostics   # convergence, objective, provenance, input hash
emf.save('run/emf_fold0')        # .npz coefficients and .json diagnostics
restored = FrozenMatrixCompletion.load('run/emf_fold0')
assert (restored.predict_matrix() == prediction).all()
```

Input must hide **both orientations** of each unordered pair. Diagonal labels
are rejected. Asymmetric train/test masks are rejected. The optional
`observed_mask=` and NumPy MaskedArray interface deliberately ignore hidden
backing values, which is checked in the verification script. Normalization is
estimated only from observed training entries, and all predictions are inverse
transformed. Prediction arrays do not overwrite training predictions with truth.

The NG-MC core uses the legacy global NumPy RNG. The wrapper saves/restores it
around a fit. Use separate processes, not simultaneous threads, for NG-MC fits.
For reproducible small-matrix timings, set `OPENBLAS_NUM_THREADS=1` and
`OMP_NUM_THREADS=1` before launching Python. The adapter requires NumPy and SciPy;
it does not require TensorFlow, PyTorch, a GPU, or downloads at run time.

## EMF objective, gradients, and release-code differences

Let `M` be the symmetric binary observation mask, `Z` the training-only
standardized target, `F,H` be `rank x N` matrices, and `a,b` row/column biases.
The identity-link single-species objective used here is

```
R = F.T @ H + a[:,None] + b[None,:]
E[observed] = R[observed] - Z[observed]; E[hidden] = 0
S_F = inverse(K_F); S_H = inverse(K_H)
L = 0.5 sum(E**2)
    + 0.5 lambda_reg [trace(F S_F F.T) + trace(H S_H H.T)]
    + 0.5 lambda_bias [sum(a**2) + sum(b**2)]
gradient_F = H E.T + lambda_reg F S_F
gradient_H = F E + lambda_reg H S_H
gradient_a = rowsum(E) + lambda_bias a
gradient_b = colsum(E) + lambda_bias b
```

`lambda_bias` defaults to `lambda_reg`. Omitting bias terms gives the analogous
MF / K-MF objective. Both orientations are summed, as in the released matrix
objective. Predictions for an unordered pair average the two learned directions.
The core published EMF family permits arbitrary positive-definite side-information
kernels. As in its official single-species benchmark, `kernel=` is the row-factor
kernel and the column-factor kernel defaults to identity; `column_kernel=` is an
explicit optional extension. No label-derived kernel is constructed internally.
For a network `A`, a published kernel choice is `(I + rho*(D-A))^-1`.

This is an **objective port**, not a claim of identical TensorFlow1/Adam iterates.
The following differences are deliberate and recorded:

| Item | Released implementation | This adapter |
| --- | --- | --- |
| Optimizer | TensorFlow1 Adam | SciPy L-BFGS-B with analytic gradient |
| Factor initialization | `randn / max(randn)` separately for F,H | Same convention, local seeded RandomState |
| Bias initialization | `nansum(X)/2 / number_of_NaNs` | Zero after train-only centering |
| Target preprocessing | `MCScaler('std')` | Training-only mean/std, same transformation |
| Kernel solve | Explicit inverse | Cholesky solve, same SPD matrix inverse |
| Invalid kernel | Inverse may fail | Rejects nonsymmetric / non-SPD input; no hidden jitter |
| Stopping | Validation-history rule / max iterations | `ftol=1e-9`, `gtol=1e-6`, max iterations; convergence status retained |

The canonical *effective* `lambda_reg` is not blindly assigned to all upstream
`lambda_f` parameters. Inspection of the released `matrix_completion.py` gives
these exact coefficient mappings (with identical lambda for both factors):

| Upstream class | Actual factor penalty in upstream loss | Upstream lambda_f/h equivalent to our lambda_reg |
| --- | --- | --- |
| `PMF`, `PMF_b` | `lambda_upstream/2 * quadratic` | `lambda_upstream = lambda_reg` |
| `KPMF` | `lambda_upstream/4 * quadratic` | `lambda_upstream = 2*lambda_reg` |
| `KPMF_b` | `lambda_upstream**2/4 * quadratic` | `lambda_upstream = sqrt(2*lambda_reg)` |

The squared coefficient in `KPMF_b` results from multiplying an already weighted
`reg_F/reg_H` by the same lambda again. This adapter exposes the effective
coefficient instead of silently reproducing inconsistent parameter names.
The bias penalty is `lambda_b/2` in the upstream code and this adapter.
Diagnostics include the exact equivalent upstream lambdas.

## NG-MC objective and preserved algorithm

For train-only min-max scaled entries `Z` and `g(t)=sigmoid(0.5*t)`, the paper's
objective is

```
P_mix[i,j] = sum_p W[i,p] * P[p,i,j]
L = 0.5 sum_observed((Z - g(F.T@H))**2)
    + 0.5 lambda_F ||F||_F**2 + 0.5 lambda_H ||H||_F**2
    + 0.5 lambda_P ||F - F@P_mix.T||_F**2
```

`_ngmc_upstream.py` preserves the published Python3 class body; it is not a new
loss implementation. Its sequential F/H/W updates, logistic slope, burn-in
behavior, weight update, and error-increase stop all remain intact. It stops
on the next iteration after error increases and retains the most recent iterate,
rather than rolling back to the preceding one. That behavior is recorded.
The multi-network W-update cross term in this released implementation has a
`lambda_p/2` coefficient. We do not silently replace it with a newly derived
gradient. With a single RNA network this cross term is zero.

The original 2015 paper, section 3.1, specifies **row-normalized** networks.
The 2020 EMF helper `get_ppi_data` divides by `A.sum(axis=0)` despite describing
row normalization in its comment. Default `network_normalization='row'` follows
the original NG-MC paper; the optional `column` mode reproduces that EMF helper's
orientation. This is exposed and recorded, not decided using outcome scores.
Zero-degree rows stay zero. Network weights are learned without imposing new
constraints not present in the released code.

NG-MC predictions remain within the training min/max after inverse scaling;
held-out target values are never clipped. This limitation must be retained in
metrics. `networks=None` is a **network-free MC ablation**, not a network-guided
baseline and is labelled accordingly in diagnostics.

## Proposed locked search, supplied by the parent experiment owner

All selections use inner-development data only. The seed is `20261128` for
every candidate. For small gene universes clip ranks to `N-1` and deduplicate.

* EMF-b (identity kernel), separately K-EMF-b (frozen source-RNA kernel):
  ranks `[8,32,64]`, effective lambda `[0.01,0.1,1,10]` = 12 configurations per
  model. Tie bias penalty to effective lambda. `maxiter=300` during search,
  `600` for final fitting, `gtol=1e-6`, `ftol=1e-9`.
* NG-MC (one frozen source-RNA network): ranks `[12,60]`, tied
  `lambda_F=lambda_H` in `[0.01,0.1]`, `lambda_P` in `[0.01,0.1]` = 8
  configurations; `alpha=0.05`, `alpha_p=0.001`, `maxiter=300`, `burnout=0`,
  `lr_decay=1.0`, row normalization.
* Raw endpoint and fixed-natural-null residual are separate target branches;
  keep complete development and held-out results for both. Any choice between
  branches is made using inner-development scores only. Residual predictions
  are translated back with exactly the same predeclared natural baseline.
* Report failure / nonconvergence without relabelling it convergence. No tuning
  after looking at test scores, no dropped bad folds, no selective pair export.

Exact folds, phenotype definition, source replicate direction, frozen natural
baseline, kernel/network construction, primary development metric, tie breaker,
and any cross-study training policy are owned by the outer locked protocol.
These adapters do not decide them and do not access those data files.

## Verification

`python -m external_models.validate_cpu` runs synthetic-only checks for analytic
gradients, masked-label invariance, read-only parameters, exact saved-parameter
prediction reconstruction, and equality to the unchanged NG-MC core. Optional
`--benchmark` times the locked rank extremes on an N=178 synthetic matrix. The
result is an implementation check, not a biological result.
