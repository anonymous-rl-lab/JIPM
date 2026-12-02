# Parent correspondence across perturbation assays

Each comparison keeps the unordered drug-response target fixed and evaluates two ways of combining RNA and functional measurements. The synchronized kernel keeps measurements attached to the same gene. The independently symmetrized kernel removes the connection before combining the sources. ATR uses twenty outer fits and repeats the comparison with equal independent tuning budgets. The two PARPi batches apply the frozen comparison in four replicate directions.

Run from the **repository root** with the release environment.

```bash
python reproduce.py prepare
python studies/correspondence/atr/reproduce.py score --work ../correspondence-output/atr_correspondence
python studies/correspondence/parpi/reproduce.py replay --work ../correspondence-output/parpi_correspondence
python studies/correspondence/check_overlap.py studies/correspondence/atr/engine/fits studies/correspondence/parpi/observed/results/pair_ledger.csv.gz ../correspondence-output/overlap.csv
python studies/correspondence/figure/plot_parent_alignment.py --atr ../correspondence-output/atr_correspondence/analysis/primary/effects.csv --parpi ../correspondence-output/parpi_correspondence/score/summary.csv --output ../correspondence-output/correspondence_figure
```

The overlap check reproduces four rows after excluding pairs shared with the ATR panel. The figure command produces a six-row source table, a PDF, a PNG and numerical checks. The full fitted-model ledger and all increases and decreases in squared error are available in the scoring outputs. See each study's README for fitting commands and input definitions.

The reproduction entry points reconstruct released files offline and verify their original SHA-256. To prepare them for direct use in other analyses, run `python reproduce.py prepare`. Runtime files go into the extracted repository. Use a writable copy; main analysis outputs go to the directory passed to each command. The primary ATR exports and stored fold choices reconstruct all twenty fair-tuning exports. Both independent searches selected the same settings. The released kernels and fitters still support running these independent searches in full. PARPi input files share exact columns in one lossless store. The two large PARPi prediction and scoring tables are generated from the twelve frozen seed fits. See `reconstructed.json` and `parpi/input_store/layout.json` for the original file digests.
