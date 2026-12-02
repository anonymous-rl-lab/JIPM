# Numerical amendment 01: EMF convergence before test unblinding

The first sealed run completed every original candidate but several selected
K-EMF-b models reached 600 L-BFGS iterations with material remaining gradients.
Those runs are retained under `results/external_*` as numerical history.
No outer targets were extracted or scored in deciding this amendment.

The amended runs use the identical published EMF model class, the identical
effective-regularization objective, original ranks/lambdas, preprocessing,
splits, source replicates and seed. Only the solver coordinates and numerical
budget change. NG-MC grid results and frozen models are reused byte-for-byte.

For `K=L L.T`, write `F=U L.T`. Then
`trace(F K^-1 F.T)=||U||_F^2` and `gradient_U=gradient_F @ L`.
The correct inverse transformation is `U=solve(L,F.T).T`.
The column factor has the analogous transformation when a column kernel is
specified; this experiment retains the original row-kernel-only protocol.

For each inner-grid configuration, first replay the original 300-iteration
solver on the same inner-training mask. For a final fit, replay its original
600-iteration solver on train+development. Continue that solution in whitened
coordinates with L-BFGS-B, at most 5000 additional iterations, `ftol=1e-13`,
`gtol=1e-7`, `maxls=50`, `maxcor=10`. No previously fitted final model is used
to initialize an inner search; that would leak development supervision.

Synthetic checks verify objective equality, initial-prediction equality,
analytical chain-rule and finite-difference gradients, and masked-label
invariance. Equality of objective/model/initial predictions does not imply
equality of nonconvex optimizer trajectories.

The numerical eligibility gate requires finite predictions, no worsening of
the same-mask warm-start objective, optimizer success, and either whitened
gradient infinity norm at most `1e-7` or final relative objective change at most
`1.01e-13` (a fixed 1% allowance around the requested `ftol`). Both whitened and
canonical factor-coordinate gradients are recorded separately. A stop by
`ftol` is never described as satisfying `gtol`. Diagnostics preserve the last
20 objective/gradient observations, final signed and relative objective delta,
warm-start decrease, and the hash of the full numerical objective trace.

`run_external_converged.py` reselects the same candidate configurations using
development MSE only and creates `results/external_converged_{year}_D{rep}_Y{target}`.
It verifies the amendment hash passed on its command line and all implementation
hashes in the amendment. Its output schema has the same six model/form branches
plus `best_external`. The final prediction-freeze gate uses this version for
all four jobs; the old/new version is not selected using test scores.

Upstream EMF (MIT), NG-MC (GPL-3.0-or-later), official commits and original
source snapshots remain under `external_sources` and `external_models/LICENSES`.
The parent adapter README documents the original published-code lambda scaling,
bias initialization, and NG-MC translation differences. Paper PDFs are research
copies and are not part of the compact code distribution.
