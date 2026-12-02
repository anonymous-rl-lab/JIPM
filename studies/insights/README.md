# JIPM — further analyses of parent correspondence and outcome structure

The reports cover controlled test-time changes to parent identities, cross-year shifts and residual gains, Fong double-readout recovery, and the Jonikas layout control.

## Reproduce the numerical results

Run from the repository root. The shared entry point restores the required inputs.

```bash
python reproduce.py insights --out ../insight-scores
python studies/insights/jipm_mining/figures/plot_integrity.py --risk ../insight-scores/correspondence/results.csv --components ../insight-scores/response/components.csv --ranges ../insight-scores/response/gene_reweight.csv --out ../insight-scores/figures
```

The first command reads the shared Fong fits from `base/trio/fong` and frozen predictions from its sibling `studies/correspondence`. It reconstructs both crossed prediction files and checks their original SHA-256 before joining outcomes. It recalculates all nineteen source tables. The smaller tables are compared cell by cell (relative tolerance 1e-10, absolute tolerance 1e-12). Larger derived tables are checked against SHA-256 of their uncompressed original CSV bytes. The output directory includes the complete regenerated tables.

## Analyses and scope

| Folder under jipm_mining | Purpose |
|---|---|
| crossed_atr, crossed_parpi, correspondence | Sealed test-only RNA-identity exchanges on frozen native regressions; full sample-specific predictions and metadata, fit verification, original RMS contrasts, exact loss mixtures and critical rates. Fit scripts and instructions recover per-fold or per-seed files. The packed predictions and 32 fit receipts suffice for direct scoring. |
| response | Split the realized squared errors into additive gene offsets and remaining combination structure on each measured pair graph; compare the two previously frozen nonlinear kernels. |
| benefit | Reproducibility of prediction changes versus realized benefits on the same two PARPi batches; an additional conditional chooser using historical residuals; direct historical-phenotype controls. |
| fong | Source and prediction factors for a change in which parent a double perturbation resembles. |
| jonikas | Four-arm directional ranking contrast within pairs of identical measurement layouts; source rows included. |
| figures | Chart, source table, executable rendering instructions and numerical checks. |

`jipm_mining/correspondence/LOCK.md` predates inspection of the simulated RNA-identity swap predictions. Model shifts and squared losses compare measured outcomes. The hypothetical frequency of wrong test-time correspondences was imposed analytically. It is not an empirical estimate of errors in experimental annotation. Study-specific source, fitting, subgroup, outcome and tuning boundaries are documented separately in each subfolder. The historical-residual model-selection check and the historical phenotype comparison are labelled additional checks in the benefit folder. A benchmark-specific resampling range describes sensitivity to gene-panel weights.

For a full rerun of the original crossed-input inference, see `jipm_mining/crossed_atr/README.md` and `jipm_mining/crossed_parpi/README.md`. Both use inputs and fit code shipped in this repository.
