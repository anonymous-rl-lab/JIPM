# JIPM | ATR parent alignment experiment

The test asks whether the RNA and functional measurements for the same parent should remain linked when predicting the double-perturbation response. It compares synchronized with independently symmetrized product kernels on 15,750 measured combinations, in two cross-replicate directions and two fivefold partitions. The primary fit uses the published pure-J kernel settings. A second fit grants each arm the same 36 candidate settings in each outer fold. Read `ATR_REPORT_CN.md` for the results and `protocol/ATR_ALIGNMENT_PROTOCOL.md` for the locked design.

## Run the analyses

Use Python 3.12 and install `requirements.txt`. From `studies/correspondence/atr`:

```bash
python -m pip install -r requirements.txt
python reproduce.py check
python reproduce.py score --work scores_rebuilt
```

The score command runs directly on the included held-out predictions, outcome table and input-defined group assignments. It verifies pairing, recalculates both directions, performs 2,000 paired gene-node reweightings, adjudicates all six contrasts and group coverage, regenerates the figure, and checks summary statistics, ranks and decisions against the archived results. The complete assignment-level and pair-level ledgers are written to `scores_rebuilt/analysis/{primary,fair}/all_oof.csv.gz` and `all_pairs.csv.gz`. Overlapping high/low memberships across partitions are retained.

For an offline refit, the runner restores measured inputs, original folds, inner training assignments and reference fits from the shared study under `base`. Each fit uses a single BLAS thread. An empty work directory is required.

```bash
python reproduce.py prepare --work prepared_only
python reproduce.py refit --work fits_rebuilt --workers 1
```

## Results and provenance

| Path | Contents |
| --- | --- |
| `scores_rebuilt/figures/ATR_alignment.pdf` and `.png` | Overall gains and paired group gains in both replicate directions |
| `analysis/{primary,fair}/effects.csv` | Errors, paired differences and central reweighting ranges, overall and by group |
| `analysis/{primary,fair}/moderator_contrast.csv` | High-minus-low differential and its paired reweighting range |
| `analysis/{primary,fair}/largest_changes.csv` | Twelve largest gains and losses per direction, with original measurements and predictions |
| `scores_rebuilt/analysis/{primary,fair}/all_pairs.csv.gz` | All 31,500 pair-by-direction summaries for each fitting comparison |
| `engine/fits/*`, `fair/out/*` | Original held-out prediction files, immutable fit receipts, candidate grids and choices |
| `probe/results/` | All 63,000 held-out group assignments, fold thresholds, coverage, agreement and direct coordinate checks |
| `evidence/all_targets_FOR_SCORING.csv` | Original scoring outcomes with gene and pair IDs |
| `engine/reference_check.json` | Direct comparison against the original pure-J reference |
| `analysis/final/` | Frozen rule for advancing to the separate PARPi experiment and its recorded decision |
| `manifest.json` | SHA-256 manifest of every payload file |

A positive gain indicates a smaller squared error for the synchronized kernel. Ratios are computed from pooled pair-average squared losses within each direction. The high-minus-low contrast uses absolute MSE units. The sensitivity ranges describe gene-node reweighting within this ATR study. The two replicate directions share the study and the gene panel. The input-defined high/low group uses raw kernel differences before training-diagonal normalization. The two compared kernels are each normalized separately in fitting.

The locked ATR criteria triggered a separate PARPi transfer experiment. The PARPi protocol, inputs and outcomes are documented in the companion transfer package.
