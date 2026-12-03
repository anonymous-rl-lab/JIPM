# Joint Interpretation of Perturbation Measurements

**Software release v0.1.1 for manuscript v52.1**  
*When joint interpretation improves prediction from paired perturbation measurements*

Use the [figure and section index](paper/paper_index.tsv), [99-table supplement index](paper/si_table_index.tsv), and [source crosswalk](paper/source_crosswalk.tsv) to trace a result to its data and analysis. See the [Chinese guide](README_zh.md) and [v16-to-v17 audit](AUDIT_zh.md) for the release changes and evidence.

## Cite and install JIPM

Use the [GitHub repository](https://github.com/anonymous-rl-lab/JIPM) for source code, version history and instructions. The [v0.1.1 release](https://github.com/anonymous-rl-lab/JIPM/releases/tag/v0.1.1) identifies the source used in the paper. Cite its [Zenodo archive](https://doi.org/10.5281/zenodo.24764515) when reporting results obtained with this version. A [BibTeX entry](CITATION.bib) is available.

To install the [Python package from PyPI](https://pypi.org/project/jipm/0.1.1/), run the following command.

```bash
python -m pip install jipm==0.1.1
```

The study-specific inputs and reproduction commands below are distributed in the GitHub release.

## Run from a clean checkout

Use a writable checkout, CPython 3.12 on Linux x86-64 and the pinned dependencies. The Hsp12 trajectory fits require a C++17 compiler. After installing the dependencies, the included studies run offline. Each study needs a fresh output directory outside the repository.

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py verify
python reproduce.py prepare
python reproduce.py paper all --out ../jipm-paper
python reproduce.py alignment --out ../jipm-protocols
```

`verify` checks the distributed files against MANIFEST.json. `prepare` reconstructs 61 measurement and prediction paths and checks each original byte stream by SHA-256. Study commands prepare their inputs automatically. `paper all` checks the 47 paper source members, recomputes numerical results, redraws figures 1–6 and S1–S7, and compares them with v52. Read the numerical and visual receipts in the output directory.

## Choose an analysis

The table gives arguments following `python reproduce.py`. Append `--out ../unique-directory` to each scientific command. `--work` is an equivalent spelling. Run `python reproduce.py list` for the full set of modes.

| Analysis | Arguments | What is computed |
| --- | --- | --- |
| Learning, simulated directions and yeast | `base five` or `base e1` through `base e5` | Finite learner tests, direction simulations, Jonikas, Costanzo and Hsp12. E5 includes both static prediction and decoding observed trajectories on the original panel. |
| Fong, ATR and PARPi | `base trio`, or `base fong`, `base atr`, `base parpi` | Fong endpoint-margin refits, the 20 original ATR jobs, or training-side PARPi calibration and held-out prediction reconstruction. Use `base parpi` for the calibrated native nominations in S16. |
| Fong, Hsp12 and PARPi protocol checks | `alignment` | Test Fong's separable cell-line fits and tally paired changes, locate the two static Hsp12 subsets in the original panel by pair ID, and verify cross-batch PARPi choices and eligible pools. |
| Historical source records and reference feasibility | `records check`, `records simulate` | Verify 130 source records and recalculate Costanzo paired changes, reference coverage and simulation counts. The second command reruns the S9 reference simulator for seven scenarios with ten seeds each. |
| Correspondence and assignment in drug-response models | `atr-correspondence score`, `parpi-correspondence replay`, `atr-identity replay`, `atr-parent-holdout replay` | Rescore specified contrasts from frozen records. The respective study's `refit` mode estimates parameters. ATR holdout also has `splits` to regenerate its partitions. |
| Rank-four corrected nominations | `parpi-supplement all`, `parpi-supplement scores` | Refit shortlist models, or start with sealed nominees. Rescore the same choices across experimental batches under the two-replicate strong-hit criterion. |
| Other controls | `insights`, `diagnostics`, `atr-concordance`, `overlap` | Compute sensitivity and error changes, pair-level repeat concordance or transfer effects after removing ATR-overlap pairs. |
| Numerical or visual verification only | `paper check`, `paper figures` | Recalculate manuscript quantities or render all 13 figures. Read the per-figure PDF and rendered-page comparisons in the receipt. |

`base all` runs the eight primary base modules. The separate `base partner` entry reproduces the earlier pre-calibration nomination benchmark. For the difference between that benchmark and v52 S16, see [the base documentation](base/README.md) and the [audit](AUDIT_zh.md).

## Sources, versions and scope

The public release v0.1.1 corresponds to internal reproduction bundle v17. The v17 audit used manuscript v52 as its baseline. Manuscript v52.1 cites this software release and retains the figures and numerical source files used in that audit. The v15 identifiers in the reproduction instructions refer to the original workflows. The S18 command spellings and v16 short names are both accepted. In v17 the aggregate base receipt is `verification.json` in the requested output directory. The five-study and eight-study runs also write the S18-compatible `V12_REPLAY_REPORT.json`. Per-study outputs are under its named subdirectory, for example `../fong-run/fong/` for `base fong --out ../fong-run`. Compile the manuscript and SI with `build_paper.py` in the separate v52.1 paper package.

[Manuscript and code archive hashes](paper/source_archives.json) and the [historical supplement records](audit/supplement_sources.tsv) identify the inputs. [Base execution results](audit/base_validation_v17.json) and [expanded-study results](audit/scientific_alignment_runs.json) identify the fits, frozen-state replays, and measurement-level checks performed for this release. Some historical comparisons depend on released predictions or coefficients. Re-estimation of the original external PARPi adapters requires upstream files specified in [FULL_REFIT.md](base/engine/studies/parpi_external_v1/docs/FULL_REFIT.md). Third-party notices and citation guidance are in [NOTICE.md](NOTICE.md).
