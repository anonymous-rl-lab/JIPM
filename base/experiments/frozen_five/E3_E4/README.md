# E3 and E4 · Yeast direction studies

Run one study at a time from the repository root. Use a new result directory outside the distribution.

```sh
python reproduce.py base e3 --out ../jonikas-results
python reproduce.py base e4 --out ../costanzo-results
```

Generated paths in the E3 section are relative to `../jonikas-results/e3/`. Those in E4 are relative to `../costanzo-results/e4/`. The runner restores the checked engine and measurement archives into a private temporary directory. The module-level runner `base/experiments/frozen_five/E3_E4/replay.py` also accepts `--engine /path/to/engine` and `--study both`. Execution uses the release's offline CPU Python environment. The verifier compares every row and column against the losslessly stored per-study CSV references. IDs, categorical calls, booleans and integers must match exactly. The receipt separately records how many regenerated CSV texts match the archived bytes exactly (after removing gzip containers). Continuous fields also undergo a numeric check with relative and absolute tolerance of 1e-10. References are used for checks and are not estimator inputs.

## E3 · Jonikas

The main run refits the original PaD, matched additive, pure-joint and retained-input arms on the original outer/inner splits. It independently computes the registered prediction, looks up the other ordered row to reconstruct the exchanged score and margin, and replays the frozen donor inference. `entries/jonikas_paired.csv` includes all 168 ordered rows and identifies four repairs and zero losses among the 21 annotated directions. `native/layout/layout/paired_contrasts.csv` gives the four-arm metadata contrast (0.189504 in direction AUROC).

The separate curve audit replays the retained fold-specific A/B/C parameters and the sealed 84 × 9 training profiles. It computes the held-out scores independently and evaluates the position-only diagnostic on all folds, including its inner objective. The three fitted arms score 20/21 each. The post-fit diagnostic is recorded separately in `case_audit/jonikas_21_annotated.csv`. The 84 configurations, identities and prediction-time features come from the packaged training engine. The training curves, query residuals and locked inner objective profiles come from the original curve study. The bundled file `curve/pilot/feature/rho_identity.json` beside this README identifies the original source matrix. The example writes its copy to `curve_checks/rho_pilot/feature/rho_identity.json`, where the independent audit checks the retained feature values. The three curve-result CSVs used as inputs/checkpoints preserve the original numeric text without rounding.

The module-level runner’s optional `--refit-curves` switch additionally runs the supplied historical PyTorch optimizers for all 84 A/B/C folds and all 756 profile points, then applies the same prediction and objective checks. It requires CPU PyTorch 2.5.1 in addition to the release requirements. The default replay starts the secondary curve analysis at the frozen fold parameters and profile and does not require PyTorch.

## E4 · Costanzo and external references

The original PaD/additive refits and the independent entry use 657 labeled pairs. The sensitivity rerun reconstructs the phenotype coordinates from 957 raw layouts, including 31 pairs missing a single-mutant measurement, checks the reconstructed matrices exactly, and refits the scale on 15 distinct inner/outer training subsets. The new gate is selected using only nested out-of-fold predictions; the verification repeats this operation with each of the five corresponding test folds masked. Counts, all fold selections and all 657 margins are saved under `entries/`, `verified_foldscale/` and `override_support/results/`.

The 47-pair study re-fits four arms before reference comparison. The 386- and 23-pair studies recount preserved prediction/reference ledgers, including unscorable cases. The 49-pair Jurkat tracking study repeats the nomination from the packaged K562 projection, scores the six measured relations from the Jurkat measurement projection and repeats the leave-one-GEM evaluations. A joined result with missing measurements appears in `jurkat_check/ledger/FINAL_49_tracking.csv`. The 47-pair biochemical reference, 657 expression-asymmetry labels and Jurkat tracking rows have separate denominators.

A successful run writes `verification.json`. The result directory also contains underlying study logs and regenerated data, including pair identities and losses.
