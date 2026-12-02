# Published baselines and the independent PARPi screen

## What is being compared

The present task predicts a held-out, unordered two-gene perturbation's
drug-treated scalar endpoint in a partially observed K562 screen. Each model
may use target-repeat training/development labels for other combinations. All
labels of an evaluation pair, including its guides and layouts, stay outside
training. This is neither zero-shot transfer between drugs nor prediction of a
double-perturbation transcriptome. The same pair's DMSO double-perturbation is
measured input; only its drug-treated target endpoint is held out. The endpoint
is NTC-centered log2 count change, not the source authors' population-doubling-
normalized gamma/tau growth phenotypes or the subsequent gammaGI/tauGI scores.

| Method/resource | Verified primary publication | Relevance and treatment in this study |
|---|---|---|
| EMF, including bias and kernelized variants | Fan J, Li XC, Crovella M, Leiserson MDM. *Matrix (factorization) reloaded: flexible methods for imputing genetic interactions with cross-species and side information*. Bioinformatics 36(Suppl 2), i866–i874 (2020). DOI: https://doi.org/10.1093/bioinformatics/btaa818 | Published quantitative GI matrix completion with optional side information. We implement the stated single-species objectives, compare EMF-b and K-EMF-b, and explicitly document their adaptation to this endpoint/residual. |
| NG-MC | Zitnik M, Zupan B. *Data imputation in epistatic MAPs by network-guided matrix completion*. Journal of Computational Biology 22(6), 595–608 (2015). DOI: https://doi.org/10.1089/cmb.2014.0158 | Published real-valued E-MAP completion using gene networks. The released Python 3 core is preserved; train-only normalization and input-derived RNA/functional networks are documented adapters. |
| Dango | Zhang R, Bafna M, Ma J, Ma J. *Dango: Predicting higher-order genetic interactions*. Cell Systems 17(6), 101593 (2026). DOI: https://doi.org/10.1016/j.cels.2026.101593 ; https://pubmed.ncbi.nlm.nih.gov/42034054/ | A relevant, newly published higher-order comparator. Its published proof of concept is trigenic yeast GI prediction. Applying it to this two-gene K562 endpoint requires a separate declared adapter; it is not presented as a completed comparison here. It remains relevant for the paper's higher-order experiments. |
| PARPi screen | Simpson D, Ling J, Jing Y, Adamson B. *Mapping the Genetic Interaction Network of PARP inhibitor Response*. bioRxiv (2023). DOI: https://doi.org/10.1101/2023.08.19.553986 ; https://pmc.ncbi.nlm.nih.gov/articles/PMC10462155/ | PARP/PARPi denotes the independent real screen, not a competing algorithm. The verified source remains marked as an unreviewed preprint. The method papers above are peer-reviewed; that does not change the data paper's status. |
| K562 single-perturbation RNA | Replogle et al., *Mapping information-rich genotype-phenotype landscapes with genome-scale Perturb-seq*, Cell 185(14), 2559–2575.e28 (2022). DOI: https://doi.org/10.1016/j.cell.2022.05.013 ; Figshare article https://api.figshare.com/v2/articles/20029387 ; exact file https://ndownloader.figshare.com/files/35773217 | Independent single-perturbation pseudobulk RNA. All 8,248 columns are retained. Frozen HGNC/construct mappings avoid drift when a live annotation file changes. |

EMF's original paper evaluated quantitative yeast GI imputation and compared
against then-leading deep-learning methods. That supports choosing it as a
serious external family; it is not a claim that EMF is the universal 2026 SOTA,
or that a ranking transfers unchanged to K562. Competitiveness in this task is
assessed using the frozen held-out predictions in the accompanying report.

## Exact implementation sources

- EMF: https://github.com/lrgr/EMF , commit
  `f7a144812a2446a09b08a6a4b3abf624205b28e0`, MIT license.
- NG-MC: https://github.com/mims-harvard/ngmc , commit
  `0ac02cdac02ee66a763f67d66159cbcba0254dab`, GPL-3.0 license.
- Original files, licenses and Git-blob/source manifests are in
  `external_sources/`. The NG-MC Python 3 translation retained in
  `external_models/_ngmc_upstream.py` comes from the pinned EMF source tree.
- `external_models/README.md` describes the explicit bias-initialization,
  regularization-parameterization, normalization and network conventions.
- The CPU EMF adapter preserves the objective, not the original TensorFlow 1
  optimization trajectory. The pre-test numerical amendment uses equivalent
  Cholesky coordinates and a longer fixed optimization budget. Finite-gradient,
  hidden-value masking, objective equivalence and saved-coefficient replay
  checks are included. Neither solver success nor these checks establish a
  global optimum of the nonconvex factorization.

The external-paper PDFs used for source inspection are not redistributed in
the compact code package. Publication links and the code licenses are retained.

## Data provenance and scope

Official raw counts, guide library and SOFT metadata are in GEO GSE284018:
https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE284018

The exact URLs, byte counts and SHA-256 values are retained in
`raw/PARPi_download_manifest.json` and `raw/RNA_HGNC_download_manifest.json`.
The 2023 batch is primary and 2022 is secondary, as fixed before test access.
The two batches differ in treatment schedule and technical sequencing history;
each receives its own train/development fit. They are not pooled as homogeneous
replicates, and this is not a train-2023/test-2022 zero-shot experiment.

The source paper's linked analysis repository could not be retrieved during
this study. The raw counts are available and were reanalyzed through the
documented PaD extraction. Accordingly, the release claims exact reproduction
of this new, explicit endpoint analysis, not exact reproduction of the source
authors' original GI-null-model software or published GI benchmark numbers.

This work is computational reanalysis of measured public experiments. No new
wet-lab experiment, clinical effect, pathway direction or molecular causal
mechanism is established by endpoint prediction alone.
