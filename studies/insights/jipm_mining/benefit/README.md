# Cross-batch reproducibility of the prediction shift and its observed benefit
Run `python studies/correspondence/materialize.py parpi` from the repository root. Supply the restored file `studies/correspondence/parpi/observed/results/pair_ledger.csv.gz` to both scoring commands.

```bash
python repeat_benefit.py /path/to/pair_ledger.csv.gz results
python residual_direction.py /path/to/pair_ledger.csv.gz results
```

The scripts use Python, numpy, pandas, scipy, threadpoolctl. The first script recreates cross-batch comparisons with no new JIPM fit. The second script performs the single follow-up calculation described in secondary_scope.md. In all result tables with numerical direction fields, 1 or 2 gives the functional input replicate predicting the other replicate, and 0 averages the two directional results before forming a batch-level metric. In correlations the variable “delta” is aligned minus independently symmetrized predictions and “gain” is independent squared loss minus aligned squared loss. The model-selection benefit is computed against the lower-loss of the two global model options in these panels (always retaining alignment). The 2,000 node reweights use common seed 20261130. For rank correlations, the ranks and fitted gene terms are held fixed under reweighting; results describe sensitivity to the composition of this evaluated gene panel. Positive/negative labels in the ledgers describe relative fit error, not gene regulation.

The two years are batches of one study, not independent studies. Predictive use of the prior-year residual requires observed drug-treated double perturbation measurements of that same pair in the source batch. An unmeasured target batch's held-out outcome is used for scoring only. The source and target years' models used their respective training combinations. This secondary comparison measures selection between two existing predictors, conditional on availability of old matched outcomes. A claim about the best use of prior measurements needs a matched direct historical-phenotype benchmark.
