# Matched ATR parent coverage model fits

The two prediction arms use the ATR v13 Nyström product kernels. Each one selects its own configuration over 36 combinations (2 expression kernel widths × 3 functional widths × 6 regularization strengths), with 64 expression principal components and up to 1,536 landmarks. Native centering, ranking/tie conventions, baseline sources and measurement extraction are retained. Expression preprocessing uses only distinct training donors in each mapping; a query receives its prediction-time molecular and phenotype measurements. The original and the five fixed v13 derangements have the same gene inventory. Each reassignment is bijective, including among held-out genes.

The only change made to the native equal-budget trainer is the inner split validation. It verifies that the inner training, validation and buffered bridge rows are pairwise disjoint, together span the full outer training set, and are disjoint from the outer test. Buffered edges are absent from all inner fitting/scoring, then restored at the final fit. The protocol hash inherited by training_complete.json describes the original kernel training specification; exact new split, label, map, trainer and driver digests are recorded in map_receipt.json. The upstream native trainer SHA256 is 9e18cf18b02675f145fc51fdcbbd9e9f337219685a99216644d1228806aa9e07. The unchanged original core SHA256 is e73a979dc1b976fc63ee1aa6d85ef0ea941b70ecdbae2bd1dc1afbccaea59422.

From the extracted archive root, supply the standard v13 prepared ATR data under prepared/data, copy or link engine/atr_core.py under prepared/code/atr_core.py, and generate split/label files first. Then run:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python engine/train.py --prepared prepared --out fits --workers 2 --threads 2
```

Optional --splits b0_unseen --mappings real --reps 1 runs one dual-arm refit. Completed jobs are published atomically. Restarting the exact command verifies digests for finished jobs and fits any remaining jobs. Paths are resolved by CLI argument. Preserve outputs separately for any further protocol or code change.
