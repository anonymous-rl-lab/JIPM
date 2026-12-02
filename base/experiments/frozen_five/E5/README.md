# E5 · Hsp12 endpoint attribution

Run from the v17 repository root with installed dependencies from the frozen environment, Python 3.12 and a C++17 compiler named `g++`.

```sh
python reproduce.py base e5 --out ../hsp12-results
```

Use a fresh output directory. The launcher restores the Hsp12 source and data from the shared native engine into that directory and runs offline. It refits the native 36-, 56- and 144-pair comparators, the nested 29-slot decoder and the static, paired-amplitude model. Native source commitments, including the 36- and 56-pair splits, are checked before scoring. Training and scoring use separate steps for the 92 early forecasts.

| Information at the time of prediction | Denominator | Frozen result and comparison |
|---|---:|---|
| Static KCl and expression, two unseen parents | 36 | 21/36 both ends correct; 0/15 switches and 21/21 stable. |
| Same measurements, one seen parent | 56 | 37/56; 1/17 switches and 36/39 stable. Compared with P_D_T, SCH9–TPK2 gained and SOK2–WHI2 lost. |
| Static KCl and expression, both genes excluded per outer fit | 144 | Paired-amplitude kernel 99/144; 5/42 switches and 94/102 stable. |
| Focal double trajectory available, both score families evaluated with the same absolute-margin decoder and 29 slots | 144 | Joint scores recover 113/144 pairs including 21/42 switches. Additive scores recover 111/144 pairs including 20/42 switches (v52 Table S80). |
| Focal double trajectory available, both decoders have 29 slots | 144 | Absolute margin vs nested logistic with the same J scores, 113/144 vs 110/144. Gained four, lost one. Switches 21 vs 19; both extra switches are MSN5–TPK3 and MSN2–ELP6. |

The 36/56 cohorts use 280 training labels and 52 dual-readout development pairs. All 36 and 56 pairs belong to the original 144-pair development panel. The 92 static forecasts use distinct held-out pairs with both or one parent excluded from fitting, respectively. The static and observed-trajectory protocols use different prediction-time inputs. Known-endpoint forecasts are reported separately. For the 524-query supplement the replay refits raw repeat trajectories and scores archived fixed predictions. The neural control in the static study uses retained scores. The main decoder is refitted from the original measurement inputs.

## Evidence and checks

The example writes `transfer/`, `subexperiment/`, `native/` and the numerical `verification.json` under `../hsp12-results/e5/`. The `reference/`, `audit/` and `proxy/` directories below are bundled sources beside this README.

- `transfer/` contains paired scores, the pre-scoring prediction seal, the 52 inner fits, changes by comparator and stratified counts.
- `subexperiment/` contains the 92 early protected decisions and corrected/lost pairs at the matched decoder budget.
- `native/` contains per-relation calls, the 144-pair static model isolation checks, the known-endpoint study and the source-trajectory checks.
- `reference/` holds the frozen E5 scientific outputs. All 27 CSV tables are checked cell by cell, including full-precision scores. The check also records exact uncompressed byte agreement and compares two prediction seals. Twelve previously published repeat-reference tables are stored as SHA-256 hashes and checked against regenerated tables.
- `audit/` and `proxy/` contain the selected original Hsp12 source, published Gutin input sheets, frozen controls and source provenance used by these analyses. Fitted intermediates are regenerated. Source definitions and accession links are in `audit/response_audit/evidence/input/source_manifest.json` and `proxy/decisive_work/replays/supplement/pad_expression_direction/repeats/data/provenance.json`.

The launcher writes `verification.json` only after the studies pass. Source tables, decision records and confidence about coverage must be interpreted using the endpoint and measurement conditions in the table above.
