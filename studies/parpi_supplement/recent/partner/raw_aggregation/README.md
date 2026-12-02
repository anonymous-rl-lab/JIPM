# Reconstructing niraparib sensitization from GEO GSE284018

Run `python rebuild.py --out ./geo_cache` from this directory with Python 3, NumPy and pandas. This fetches the two author phenotype tables, two construct count tables and guide reference from the NCBI GEO series supplement, verifies the five SHA-256 digests and reconstructs the year-specific fitted-pair tables and single-perturbation controls. Existing source files with matching digests can be reused. Optional arguments `--truth-dir /path/to/jipm_top3/inputs` and `--single-table /path/to/u42/partners/results/inputs/partner_singles.csv` verify the held-out reference and comparator from the original pre-ranking release. The training CSV is produced before that check. Its columns include pair identity, original fit partition, guide support, Rho, Gamma and Tau by replicate.

Primary source: Simpson et al., [GEO GSE284018](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE284018). [GEO supplementary data directory](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE284nnn/GSE284018/suppl/).

The author tables give guide and orientation-specific `Rho.R1` and `Rho.R2` for the response to niraparib. More negative values indicate stronger sensitization. The count tables supply the original two time-zero measurements used for eligibility. The original analysis checks single-guide coverage, guide positions and dual-replicate T0 counts. For an eligible unordered double perturbation, average its qualifying author-measured construct values separately in each replicate. For singles, use guide/non-targeting constructs in both orientations, average within guide and then average the two qualifying targeting guides. The gene-level means and candidate rankings are derived for this experiment.

The archived assignment and RNA coverage metadata (`initial_pair_split.csv.gz`, `gene_mapping_coverage.csv.gz`) are the JIPM study's fixed inputs. `audit_t0.py` and `make_single_anchors.py` originate from the existing PARPi and partner-choice releases. The base training source tables include only `train` and `development` unordered pairs. No held-out pair from either year occurs in either fitted-pair table. Repeated use of the same parent with other partners is permitted.

| Quantity | 2022 | 2023 |
|---|---:|---:|
| Rows in official count matrix | 1,301,881 | 1,301,881 |
| Rows in official phenotype matrix | 1,219,918 | 1,153,489 |
| Eligible fit pairs after original RNA and construct QC | 36,807 | 35,408 |
| Nomination-pool pair phenotypes recovered | 6,486 | 6,258 |
| Genes with both targeting guides measured for the single control | 370 of 371 | 361 of 366 |

In both batches and both replicates, the largest absolute discrepancy in recovered query-pair Rho is 2.23e-16 or less. For the two single controls per gene the maximum is also below 2.23e-16. The JSON receipts give the exact values and counts.
