# Test-only parent correspondence replay on ATR

From the repository root, run `python studies/correspondence/atr/reproduce.py prepare --work output/atr_prepared`. SOURCE below is the absolute path to `output/atr_prepared/prepared`. SEALED is the absolute path to `studies/correspondence/atr/engine/fits`. This stage reads prediction columns and requires about 1 GB of RAM per worker.

```bash
python replay_atr_cross.py --source SOURCE --sealed SEALED --out rerun --workers 2
```

out/predictions.csv.gz has one record per outer query, keyed by input_rep, repeat, fold, row_id, pair_id and HGNC identifiers. pred_sync is the original synchronized fit, pred_cross is its prediction under a query-only RNA parent swap, and pred_independent is the previously frozen normalized independently symmetrized fit. All training identities and labels used in the recovered fit match the source, and the held-out scoring outcomes are never read in this step. The archive supplies each fold's replay receipt and a single aggregate SHA-256 seal. All calculations in this stage operate on K562 assay inputs and frozen predictors.
