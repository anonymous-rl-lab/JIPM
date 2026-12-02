# PaD Fong 1.0

The frozen Fong model predicts which single perturbation a double resembles in MCF7 and MDA-MB-231 at day 9. It uses the two early culture repeats, parent effects, measured early double phenotypes, and a ridge fit to the mean day-9 midpoint displacement across cultures within each cell line, and culture-specific fits to the deviations. Both cell-line outputs use the same feature design. The squared loss and ridge penalty separate across outputs, so each output has its own coefficients. The model shares information through the mean across culture repeats and the gene and early-signature coefficients reused when a parent occurs with different partners. Positive scores select gene A, negative scores select B, and ties are unassigned. The precise measurement roles and preselected settings are in `measurement_map.json` and `freeze.json`.

Run `python reproduce.py base fong --out ../fong-results` from the repository root. Input tables are included and the sequence runs offline. Use the dependency versions in `requirements.txt`. BLAS calls use one thread. Generated Fong results are in `../fong-results/fong/`. From the same repository root, users may also run `python base/trio/fong/model/predict.py INPUT_EARLY.csv OUTPUT.csv` to apply the frozen coefficients directly using the same normalized early measurements.

## What is regenerated

* Lossless decoding restores the original normalized early and late training tables and fold assignment. Each source CSV has a decompressed-byte SHA-256. Training uses 4,547 pairs in folds 2–4; the stored model signature includes the original fixed feature dictionary. Training re-estimates the parent lookups, the shared regression and its two culture deviations, and checks every coefficient against the saved state.
* Inference reads early measurements and the fitted state only. The two margins are re-evaluated for every early pair; the 2,713 evaluation and 1,833 development pairs each supply two target-culture records. The CSV-readback representation of all 18,184 endpoint margins, including exact ordering and signs, is checked against hashes from the original prediction files. Both folds are exported in `fong_margins.csv.gz`.
* The two primary controls are independently trained with their original selection and alignment rules. The frozen endpoint-by-endpoint comparison is also fit from its original specification, including RNA covariates for that control. All three sets of predictions are verified against the published endpoint signs for the held-out records. RNA is used only by relevant comparators.
* The evaluation labels are restored after prediction. The original paired scorer identifies which measured late single is closer to the late double, then evaluates both endpoints in both target repeats. It reproduces the frozen scorecard and per-culture CSV files byte for byte, using 5,000 shared-gene reweightings, and all 148 comparator-specific switch repairs/losses. Strict switch and stable scores require consistent measured truth and correct predictions in both repeats. The complete 2,713-pair × three-comparator ledger is exported in `relations.csv.gz`.

| Method | Correct records / 5,426 | Strict switches / 326 | Strict stable / 813 |
|---|---:|---:|---:|
| PaD Fong 1.0 | 3,723 | 164 | 638 |
| Original simple rule | 3,541 | 133 | 623 |
| Original additive | 3,525 | 131 | 617 |
| Separate endpoint fits with both early repeats and parental RNA | 3,698 | 164 | 638 |

Against the original simple rule, the fixed fit repairs 404 and loses 222 record-level predictions. On strict switches, it repairs 48 and loses 17. Against the original additive model, the corresponding switch counts are 45 and 12. Against the separate endpoint fits, the strict-switch repair and loss counts are both 13.

The reproducibility inputs begin at the normalized tables and RNA array used by the original training. Source measurements are from Fong et al., Supplementary Data 1, https://doi.org/10.1038/s41588-024-01971-9. `freeze.json` records the identity of the upstream complete four-panel archive, including the guide preprocessing. `reference/` retains the original scorecards, repeat outcomes and switch decisions. No candidate search over other studies is required to rerun this fixed Fong experiment.
