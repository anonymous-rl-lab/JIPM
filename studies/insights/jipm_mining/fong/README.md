# Fong: what changed when the double perturbation changed its closer parent?

Point estimates use all 2,713 evaluation pairs and the exact archived model. In each cell line and culture repeat, define the parent order U = sign(B − A) and midpoint side V = sign((A+B)/2 − AB) on the measured phenotype scale. The published closer-parent label equals U×V. A switch across cell lines implies exactly one of the two signs changes for that culture. The late phenotypes for assigning these types are evaluation outcomes. They cannot be used as prospective input for selecting a predictor.

| Factor that switches across MCF7 and MDA-MB-231 | Strict switches | Exact frozen hits | Repaired / lost vs single-repeat simple | Repaired / lost vs both-repeat separate-endpoint |
| --- | ---: | ---: | ---: | ---: |
| Parent order in both cultures | 80 | 54 | 10 / 9 | 3 / 4 |
| Double's midpoint side in both cultures | 155 | 76 | 26 / 4 | 8 / 8 |
| Different sign factors in the two cultures | 91 | 34 | 12 / 4 | 2 / 1 |
| All | 326 | 164 | 48 / 17 | 13 / 13 |

All 21,704 single-parent phenotype values on held-out pairs (2,713 × two parents × two cell lines × two cultures) match the frozen training-derived lookups with maximum absolute error zero; all 10,852 parent/culture lookups use the early signature, with none falling back to the gene median or regression. Single-parent measurements are shared between many combinations by construction of this screen. The resulting parental order matches all 10,852 measured signs, including one tie. Predicting the double's location relative to the recovered parental midpoint accounts for the entire residual assignment error among the 326 strict switches and 813 strict stable pairs. Both sign factors are correct in all four assignments for each of the 164 exact switch hits. The original analysis keeps the evaluation double's day-9 readout held out. This is a known-parent, new-combination prediction.

Changing midpoint side refers to movement relative to a potentially changing parental midpoint. A change in this factor does not isolate a physical effect of the double alone, and a sign decomposition is not a molecular pathway assignment.

## Run

Run from the repository root using the release environment.

```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python studies/insights/jipm_mining/fong/audit_factors.py --study base/trio/fong --out replicated
```

The script verifies both v12 evaluation-margin hashes, reconstructs the measured and predicted factors, checks published counts and writes a pair ledger and all 5,426 pair-culture rows with their measured and predicted factors. protocol.md was written before scoring this analysis. Following the initial factor summary, the script traced training lookup provenance and descriptively stratified the already archived 148 switch repairs and losses. No parameter or cutoff is fitted. The three observed strata and the factor-specific relative gains describe this previously analyzed study. Target measurements are kept out of frozen model execution.

Outputs in results/: summary.csv, pair_ledger.csv.gz, measurements_and_signs.csv.gz, parent_estimate_audit.json, published_switch_changes_by_factor.csv.
