# Direction, phenotype and nomination studies

Use the repository's top-level launcher. Select `base five` for the five direction and endpoint studies, `base trio` for Fong, ATR and PARPi, or select one study. Each command writes a fresh external output directory and verifies its generated results against archived reference values. Every base operation writes its scientific outputs under `<out>/<study>/`, including single-study runs. For example, `python reproduce.py base parpi --out ../parpi-results` writes the S16 scored nominations to `../parpi-results/parpi/partners/scored_ledger.csv.gz`. The numerical receipt is `../parpi-results/parpi/verification.json`, and `../parpi-results/verification.json` indexes the completed study. The application and experiment directories describe each study’s definitions and precision checks.

| Study | Computation and check |
| --- | --- |
| e1 | Refit four learners on each of nine B1 blocks and the remaining B2–B6 blocks. The native simulator restores deterministic B1 reference files on demand and checks their original SHA-256 values. Reconstruct the representation experiment at the individual prediction level. |
| e2 | Refit the statistical and structural mechanisms and evaluate the changes of direction. |
| e3 | Refit Jonikas under the original endpoint splits and verify the four-arm results and relation-level predictions. Secondary curve predictions use the released fold coefficients. |
| e4 | Refit the Costanzo and biochemical comparisons and check the transfer and eligibility records. |
| e5 | Refit Hsp12 static predictors on the 36- and 56-pair subsets, and reconstruct static, conditional and observed-trajectory results on the original 144-pair panel. Archived predictions supply the neural comparator. |
| fong | For each cell line, fit the cross-culture mean and two culture-specific deviations on 4,547 training pairs. Compare the fitted coefficients and all 18,184 margins to the frozen records. Repeat the strengthened endpoint control. |
| atr | Refit all 20 outer models on observed measurements and score both reciprocal replicate directions. The two reference models in the application comparisons and the joint model in the correspondence check retain their original float64 predictions. |
| parpi | Estimate the four calibration coefficients from training-pool out-of-fold scores. Replay original fitted predictions and compare all 198 reference MSE values. Use sealed outputs for the 1,174 partner nominations. |
| partner | Independently replay the matched nomination benchmark used as a reference in the current application. |

The PARPi capsule keeps the four full average score tables, the two models whose three individual seeds enter the verification, the two models used in each of the twenty training-pool coefficient fits, and the two training target tables. `evidence/lineage.json` lists the SHA-256 and row counts of each original and retained table. The current pipeline verifies all reported output fingerprints, including the gains and losses. Reference scores in `references/` are source tables for comparisons used in the paper.

`engine/` preserves the original study programs, third-party notices and historical hashes used to reconstruct inputs. Its `PAPER_SHA256SUMS` records paths in an earlier full release. The Hsp12 study uses three of these hashes to verify shared measurement files. For this distribution, `python reproduce.py verify` from the GitHub root checks the v17 release manifest. Each completed `base` command writes `verification.json` at the requested output root, with paths to its per-study receipts.

For `base five` and `base all`, `<out>/V12_REPLAY_REPORT.json` also uses the filename, study status and per-study `checks` fields documented by the original v12 runner and v52 S18. Its `version` identifies the report format. The `code_release` field identifies v17, and its timestamps and per-study checks come from the current run.
