# ATR alignment scoring

Each row in the blinded fit output identifies an unordered candidate pair, an input assay replicate, the opposite target replicate, and an outer split. A pair receives two scores in each replicate direction, one from each fivefold partition. The loss is the squared difference between that held-out response and its prediction. Pair-level MSE averages the two losses. Positive gain equals independent-alignment loss minus synchronized-alignment loss. Relative gain uses independent alignment as the denominator.

The alignment score and its threshold are computed without test outcomes before this stage. A relation can belong to the high group in one partition and the low group in the other. Each prediction contributes half a pair to its assigned group. The high and low group means divide the weighted error sums by the corresponding number of pair equivalents. Group-specific distinct-pair counts can therefore overlap. The unsigned score itself measures kernel sensitivity to parent alignment, so high group membership does not specify which model better predicts that relation.

The archived ATR algorithm samples 178 HGNC gene nodes with replacement and weights each observed pair by the product of its endpoints' sample multiplicities. All models, strata and replicate directions use the same 2,000 draws and the same seed. The reported central 95% ranges describe the sensitivity of the fixed held-out fits to gene reweighting. The two readout directions come from one screen, and the two partition predictions for each pair stay together.

From the project root, map `ORIGINAL` to the archived ATR tree containing prepared/data and results; replace output roots as needed for a packaged replay.

```sh
ORIGINAL=release11/validation/run/atr
EXPERIMENT=jipm_align
OPENBLAS_NUM_THREADS=1 python -B "$EXPERIMENT"/analysis/check_scorer.py \
  --reference-results "$ORIGINAL"/results --output "$EXPERIMENT"/analysis/scorer_verification.json
OPENBLAS_NUM_THREADS=1 python -B "$EXPERIMENT"/analysis/score_alignment.py \
  --fits "$EXPERIMENT"/engine/fits --moderator "$EXPERIMENT"/probe/results/moderator_oof.csv.gz \
  --targets "$ORIGINAL"/prepared/data/all_targets_FOR_SCORING.csv \
  --protocol "$EXPERIMENT"/protocol/ATR_ALIGNMENT_PROTOCOL.md --output "$EXPERIMENT"/analysis/primary
OPENBLAS_NUM_THREADS=1 python -B "$EXPERIMENT"/analysis/score_alignment.py \
  --fits "$EXPERIMENT"/fair/out --moderator "$EXPERIMENT"/probe/results/moderator_oof.csv.gz \
  --targets "$ORIGINAL"/prepared/data/all_targets_FOR_SCORING.csv \
  --protocol "$EXPERIMENT"/protocol/ATR_ALIGNMENT_PROTOCOL.md --output "$EXPERIMENT"/analysis/fair
python -B "$EXPERIMENT"/analysis/adjudicate.py --primary "$EXPERIMENT"/analysis/primary \
  --fair "$EXPERIMENT"/analysis/fair --protocol "$EXPERIMENT"/protocol/ATR_ALIGNMENT_PROTOCOL.md \
  --out "$EXPERIMENT"/analysis/final
```

The score-only replay checks rows and split-level identities before loading outcomes, and compares available per-fold predictions with their original digest. Each analysis directory contains all held-out observations, all 15,750 relationships in each direction, fold and group summary tables, the 12 largest improvements and losses per direction, and a checksum receipt. The auxiliary always-synchronized versus high-only-synchronized comparison describes how a high/low routing policy would behave. The six predeclared gate contrasts and the coverage condition are assembled separately in `final`.
