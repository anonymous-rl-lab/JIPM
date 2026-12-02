# Equal-budget ATR sensitivity

For each of the 20 original outer folds and response directions, the synchronized and independently symmetrized product kernels each receive 36 inner validation candidates. Both use 64 RNA PCs and 1,536 landmarks. The RNA inverse bandwidths are 0.1 and 0.5, functional inverse bandwidths are 1, 2 and 4, and ridge penalties are 0.0001, 0.001, 0.01, 0.1, 1 and 10. Each kernel uses its own mean diagonal computed over the training rows. The training script reads the input features, original split, and fold-specific training labels. The full training grids record all inner MSE values.

Use a prepared ATR subtree containing the original code/atr_core.py, data/eligible_features.csv, data/gene_quality.csv, data/gene_expression.npz, protocol/splits and protocol/training_labels. The verification step additionally uses results/*/selected_configs.json from the prepared subtree. From the experiment directory, set ATR to that subtree’s path and run:

```bash
jobs=()
for r in 0 1; do
  for f in 0 1 2 3 4; do
    for d in 1 2; do jobs+=("r${r}_f${f}:${d}"); done
  done
done
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python fair/fit_sensitivity.py \
  --prepared "$ATR" --jobs "${jobs[@]}" --output fair/out
python fair/seal_sensitivity.py --prepared "$ATR" --output fair/out --primary engine/fits
```

A completed fold is resumable. Use a fresh output directory for a new fit. To parallelize, assign disjoint job lists to independent processes. The original protocol digest is verified before fitting. Options for the full publication workflow and input restoration are given in the parent README.

Selection uses only the original inner development subset in the outer-training partition. Within a bandwidth pair, the largest penalty within 1e−10 of minimum inner MSE wins. Across bandwidth pairs, the smallest inner MSE wins, with deterministic tie resolution. The covariance is computed in centered landmark coordinates before Nyström whitening for the inner search; this is an algebraic regrouping of the original ridge path. The final refit uses the original numerical Nyström and ridge routines directly. It reestimates PCA, normalization and landmarks on the entire outer training partition. A fit-feature versus collapsed-landmark check verifies all final evaluations. The final seal compares the archived selected joint model's inner MSE per fold and compares primary and sensitivity predictions when their selected parameters coincide.

The output subfolders contain `inner_grid.csv`, `selected.json`, `predictions.csv.gz` and `training_complete.json`. The seal writes `choices.csv`, `numerical_checks.csv` and `sealed_predictions.json`. The score computation is in the parent analysis directory.
