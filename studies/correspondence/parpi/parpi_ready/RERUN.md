# PARPi: two-batch parent alignment test

Use the same Python environment as the ATR transfer. The entry points take the original v12 paths so inputs may be restored from the public count/RNA sources and matched-guide capsule, or provided directly by an accompanying offline input archive. This recipe fits two kernel ridge predictors for each of three seeds in each of four evaluation cells. The source files and study definitions are identified in `inventory.json` and `TRANSFER_PROTOCOL.md`.

```sh
python preflight.py --original PARP_DATA --matched MATCHED --release V12/PaD > check.json
python run_transfer.py --gate ATR_GATE/gate.json --original PARP_DATA --matched MATCHED --release V12/PaD --out FRESH_FITS --workers 2
python score_transfer.py --gate ATR_GATE/gate.json --seal FRESH_FITS/seal --targets HELD_OUT --out FRESH_SCORE
```

`PARP_DATA/{2022,2023}/data` holds eligible_features.csv, development_targets.csv, gene_expression.npz, gene_quality.csv, and (for preflight) full_split_with_QC.csv. `MATCHED` holds the four matched_features_YEAR_DREPLICATE.npz files. The v12 code tree at V12/PaD contains engine/studies/parpi_optimization_v2/code with vendor libraries. Only the scorer takes HELD_OUT; its layout is `HELD_OUT/{2022,2023}/scoring_targets/test_targets.csv`. The input and output trees must be distinct. The trainer uses the original pandas number parsing on the same training tables as v12, while the scorer rereads released CSVs with round-trip precision.

The output seal hashes all twelve seed files and the combined test-set forecasts. Each seed receipt records equality against the legacy synchronous kernel, simultaneous parent exchange and linear solver residuals. Inputs, forecasts, gene-pair identities and real endpoints remain distinguishable in the scored row ledger. `summary.csv` reports the 2,000 common paired gene-node reweighting ranges around each of the four individual contrasts. No partner is nominated or model promoted by these commands.
