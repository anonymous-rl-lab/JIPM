# PARPi partner nominations in Figure 6 and Supplementary Sections S16–S17

These analyses use two annual batches of Simpson et al.'s GSE284018 niraparib study. Each anchor receives one nomination. The shortlist is the union of the native JIPM and partner-single top three. Native JIPM supplies one initial rank. A separately fitted rank-four model provides the offset for the untreated-phenotype correction.

Run one of the following commands from the repository root, using a different empty directory for each output. The full refit restores the two byte-identical untreated-phenotype capsules from shared PARPi measurements on first use.

```sh
python reproduce.py nominations summary --out ../parpi_summary
python reproduce.py nominations scores --out ../parpi_scores
python reproduce.py nominations all --out ../parpi_refit
```

| Mode | Starting point | What it verifies |
|---|---|---|
| `summary` | Published individual decisions in `recent/full/expected/all_scored_slots.csv.xz` | Counts each hit, loss and recovery and checks the complete result against `results/nomination_summary.csv`. |
| `scores` | Five sealed method nomination files and the original shortlist panel | Recalculates every anchor's evaluation and verifies 15 outputs by SHA-256, including the complete decision ledger, opportunity sets and permissible-hit ceilings. |
| `all` | Original source-year training measurements, measured vehicle features, fixed shortlist inputs and a frozen comparator decision ledger | Refits the rank-four reference, verifies its source seal and 75,682 candidate scores, regenerates each year's candidates and repeat features, and refits the shortlist ranker, residual-neighbour and vehicle models. Checks 38 model outputs, 15 evaluation files and a separate source-isolation rerun. |

The final two modes share the nine original panel members. Their SHA-256 signatures are verified after lossless reconstruction. `all` additionally restores the original year-specific training tables (36,807 and 35,408 unordered pairs) and the two measured untreated-phenotype tables. The source split registry is recovered from the shared PARPi QC panel and checked against its original SHA-256. Public source identifiers and an optional raw GEO reconstruction entry point are in `recent/partner/raw_aggregation/`. For an optional untreated-feature reconstruction against local raw GEO data, run `recent/full/regenerate_dmso.py --help` after the full refit. All three packaged modes work offline.

The comparison in the paper concerns 1,174 within-year input/anchor slots and 291 anchors per cross-year direction. Within-year first place uses the other replicate's full-pool rank and negative drug-specific response. The cross-year strong endpoint requires negative responses and top-decile ranks in **both** target repeats. The rank-four reference, restricted untreated correction and open diagnostic selection yield 908, 915 and 934 within-year first places. The 31 of 133 shared misses recovered by the open diagnostic refer to a subset of the 1,174 decisions. The restricted and full choices consume identical fitted scores. Each decision record preserves both nominees' measured responses and ranks for the appropriate endpoint. For the fixed-choice transfer in Figure 6d and Section S17, keep the nominees, anchors, common candidate pools and two-replicate criterion fixed. Score each decision with the measurements from each experimental batch. The 2022 and 2023 batches differed in treatment schedules and sequencing histories. Running `python reproduce.py paper check --out ../paper-check` from the repository root rebuilds the three fixed-choice scoring tables.
