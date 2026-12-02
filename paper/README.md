# Reproducing the v52 results and figures

Run from the extracted repository root with the pinned Python dependencies. Choose a fresh output directory for each command.

```bash
python reproduce.py paper check --out ../paper_checks
python reproduce.py paper figures --out ../paper_figures
python reproduce.py paper all --out ../paper_all
```

`check` verifies the SHA-256 of all 47 numerical source members of the v52 paper and recalculates 152 core quantities. Additional checks use held-out observations or archived tables to evaluate yeast repairs, Fong strict-switch strata, ATR total and residual MSE, and PARPi nominations. For ATR parent coverage, reconstruction checks 168 pooled and 504 block MSE values, 90 effect points and their 2,000-draw node-reweighting ranges. The fixed-choice analysis rebuilds the three transfer tables using the same nominees, anchors, pools and two-replicate strong-hit criterion in the two batches. The diagnostic comparison in Section S13 averages the two replicate directions within batch before correlating the scores of 6,257 common pairs. The CLI study commands listed in the index provide the fitted-state replays and model-refit procedures.

`figures` redraws all six main figures and all seven supplementary figures from data and plotting code. It exports the main figures as PDF, SVG and PNG, and all supplementary figures as PDF. Figure S7 uses the manuscript filename `parpi_component_attribution_v50.pdf`. Each generated PDF is compared with the published file by SHA-256, page size, complete printed word multiset and pixel hashes at 72, 144 and 288 dpi. A failed visual or text check produces a nonzero exit and identifies the figures in `paper_receipt.json`. PDF creation metadata or font packaging can differ even when the page renders identically. Use the release's dependency versions for strict figure comparisons.

`all` runs both operations. Open `paper_receipt.json` and the numerical receipts under `checks/` for the results of your run.

## Provenance and coverage

| File | Contents |
|---|---|
| [paper_index.tsv](paper_index.tsv) | Main figures 1–6 and v52 Supplementary Sections S1–S18, with the corresponding study operation and its scope |
| [si_table_index.tsv](si_table_index.tsv) | All 99 numbered supplementary tables, their exact v52 identifiers and captions, pages and related section-level commands. Table entries include formulas, protocol descriptions, historical summaries and replayable results. |
| [source_crosswalk.tsv](source_crosswalk.tsv) | The 47 numerical members of the paper's SourceData tree, their release paths, storage forms and expected hashes |
| [data/figure_hashes.json](data/figure_hashes.json) | v52 figure identifiers, PDF paths, file and rendered-page digests |
| [data/si_plot_inputs.json](data/si_plot_inputs.json) | Historical source tables used by supplementary Figures S1–S5, with exact input digests |
| [source_archives.json](source_archives.json) | Names, sizes and SHA-256 digests of the reference manuscript, the v16 parent code archive and historical sources |

The five files in `plotters/` are the v52 manuscript's main-figure drawing programs. At runtime the 47 paper sources are assembled in a temporary directory from their release locations. Twelve manuscript tables are byte-identical to the original E1, ATR, Fong, correspondence and diagnostics study records. The crosswalk points to those records directly. Two of these tables, the ATR summary and parent alignment, each occur under two names in the manuscript. All 47 manuscript paths and hashes remain individually verifiable. The scored-slot gzip stream is recovered losslessly from the XZ payload. Section S12 supplies the ATR parent-coverage panel (Fig. S6), and S15 supplies the signed rank-two component panel (Fig. S7).

The full-context Jonikas comparison also reads the historical `data/theory_yeast/jonikas_static_metrics.csv` rows for SHVB and FULL. Their directional AUROC difference (0.017493) and 20-to-21 increase in correctly ordered annotated pairs reproduce the compact v52 summary.

The historical analytic and yeast figures (S1–S5) are drawn from the v36 source programs and quantities used in the published panels. Four historical plot tables use byte-identical members of the base-data archive. Two additional inputs are stored in `data/si_plot_inputs/`. S4 retains the published right alignment of the two JIPM labels after the historical method was renamed. The v52 PDF digests serve as independent comparison targets. Figures 1–6 and S6–S7 reproduce the PDF bytes in the tested environment. S1–S5 reproduce the visible pages at all three comparison resolutions.
