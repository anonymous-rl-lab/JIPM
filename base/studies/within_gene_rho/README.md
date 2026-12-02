# One sensitizing partner per gene

This module recreates the historical v42 partner experiment with the original unit-amplitude model (v42 Figure 7). In v52 the calibrated model and its 22 gains and four losses are reproduced by `python reproduce.py base parpi --out ../parpi-results`. Use this module for the unit-amplitude reference (21 gains and three losses). This module tests the choice a researcher makes when only one combination can be followed up for each anchor gene. It uses frozen PaD-SR and K-PMF-b predictions of treated double-perturbation abundance and the source study’s measured sensitization under niraparib in K562 cells (GEO GSE284018).

## Run the offline replay

Unzip the study and run the following command inside its directory. The path to the script can also be absolute. With the dependencies installed, the command only reads the extracted study and uses a temporary directory for calculations.

```sh
python run_replay.py
```

To keep the freshly generated tables, figure files, log and per-file verification report, choose a new output directory.

```sh
python run_replay.py --output-dir rebuilt_partner_results
```

The tested numerical and plotting runtime uses CPython 3.12.14 on Linux x86_64. Install the packages listed in `requirements.txt` into a Python environment before offline use. `runtime.json` records the release environment. Exact figure byte matching also depends on the Matplotlib font and compression libraries. The script sets single-thread BLAS and uses a clean Matplotlib configuration. It verifies the original protocol, recomputes all 20 scientific tables/JSON files from a clean directory and redraws all three Figure 7 formats. Verification checks complete byte streams by SHA-256, including all identifiers, output ordering, decimal representations and values. For the gzip-compressed result CSV, verification compares the decompressed bytes because gzip writes archive timestamps. The PDF, SVG and PNG of Figure 7 are compared against the v42 paper's published file hashes. These files are generated on demand.

## Inputs and validation

- `pairs.csv.gz` holds all 25,488 batch-by-replicate pair records: 6,258 held-out pairs for 2023 and 6,486 for 2022, each in two directions. It includes frozen model scores, untreated focal-pair measurements and measured normalized drug sensitization. Use `stage/anchor_singles_2022.csv` and `stage/anchor_singles_2023.csv` for the anchor and single-partner controls.
- Each model ranks the partners for the same anchor by its predicted treated abundance minus the untreated abundance measured in the input replicate. Each chooses one. The reference is the other replicate’s source-defined sensitization (ρ). A hit requires negative ρ and a measured rank at most ceil(n/10) among n eligible candidates. An anchor needs at least ten measured partners. Ties are broken by partner HGNC identifier. The primary results average the four task rates with equal task weights.
- `output/anchor_ledger.csv` contains all 1,174 paired decisions and `output/repairs_losses.csv` lists all 21 gains and three losses. The four PaD-SR/K-PMF-b hit counts are 283/279 and 280/279 of 291 anchors (2023), then 280/269 and 270/268 of 296 anchors (2022). The balanced hit rates are 94.82% and 93.29%.
- `output/crossbatch_changes.csv` gives all status changes against target-batch mean ρ. `output/crossbatch_separate_replicates.csv` gives each target replicate’s partner ranks. On 6,257 common pairs and 291 anchors, the mean criterion yields 280 versus 277 hits both ways. Requiring both target replicates to qualify gives 277 versus 274 for 2022→2023, and 262 versus 263 for 2023→2022. Under both mean and strict criteria, MVD–WDHD1 and PSMD13–XRCC2 are additional hits, and BRCA1–HROB loses to BRCA1–RAD54L.
- On common pools in the post hoc partner-only control, the strong-hit rates are 94.91% for PaD-SR and 94.14% for ranking by each partner’s single response. Exact-best rates are 75.26% and 75.58%. These are selections among represented genes in two batches from one K562 study.

## Source reconstruction

The offline replay starts at the paper’s original pair-level frozen inputs. No model fitting or raw construct downloads are required. To retrace how these inputs were prepared, `stage/SOURCE_README.md` identifies the public construct tables, original checksums, matching rules and normalization. The parent PaD release documents the frozen prediction files and original feature/QC records. In a separate working copy with those original inputs present, `stage/export_inputs.py` exports prediction-time scores, `stage/make_pairs.py` and `stage/make_single_anchors.py` construct the measured references, and `assemble.py` combines the resulting stages. These upstream scripts are included in their original forms; they write intermediate artifacts and are separate from the offline replay. The primary protocol and its original SHA-256 record are included verbatim. The path in the historical checksum record identifies the original working tree. `run_replay.py` verifies it relative to the current study directory.
