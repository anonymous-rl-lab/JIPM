# ATR parent-sharing experiment

Run from the package root, with a new output directory.

```sh
python reproduce.py base atr --out ../atr-results
```

The command fits all twenty models from the observed measurements, then computes fold scores, all 31,500 pair-by-direction changes, the largest gains and losses, and the two-direction MSE table. The output verification checks the SHA-256 digest of every archived outer-fold prediction file and each of the six aggregate and pairwise result files. The trained predictions are generated locally. Reference digests do not supply predictions to the trainer.

The original float32 RNA matrix has 295 gene rows and 8,248 transcripts. The ten published pair universes (two repeated five-fold partitions) use exactly the same 178 genes; each of the twenty fits is restricted to these universes. The compressed release carries every observed expression value for those 178 genes at original precision. It also carries the original gene order, transcript indices, control mean, cell counts and the complete original 24,750-row phenotype CSV. Panel coverage and source signatures are checked before fitting. The loader expands the used rows to their original positions for PCA; 117 unused rows remain missing. The reduced RNA capsule is intended for this experiment's gene panel. Reconstruct it from the original full RNA input using compact.py if needed.

Each job uses the original two-thread BLAS setting. The benchmark runs one job at a time by default. Query distances are computed in 256-row blocks using the original kernel formula and landmark order to limit memory. A separate preparation process finishes before training starts. The published gain comparisons are computed after all twenty held-out files have been sealed. The baseline hyperparameters, input encodings, landmarks, gene IDs, folds and inner decisions remain available in the source and outputs. The original kernel is also refitted as the baseline for the parent-enhanced kernel, conditional on the original fold-selected kernel settings. The original source-additive comparator's archived per-fold predictions are restored from the original release codec. The original numerical environment is required for exact hash verification (Python 3.12, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0, pandas 2.2.3, threadpoolctl 3.6.0). The training protocol is in PROTOCOL.md.
