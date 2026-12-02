# v38/v39 experiments used by paper v40

This component adds the original v38 statistical confirmation, common-SCM
confirmation, frozen path and donor audits, decoder comparison, and the real-data
attempt/failure records to the v6 code package. All paths are relative to this
directory, and the component can be moved to `studies/v38`.

## Commands

Run the parent package's hydration command first so the shared v6 files exist at
their original paths. From the repository root:

```bash
python studies/v38/verify.py --output outputs/v38_verify --base-root .
python studies/v38/refit.py --output outputs/v38_refit --study all --base-root .
```

`verify.py` writes `report.json`, `checks.json`, and regenerated endpoint tables.
It recomputes all decisions/counts and the original hierarchical bootstrap
intervals, replays the frozen donor models, checks all seven donor CSVs against
their original byte hashes, and runs the unchanged v39 audit functions for the
measured panels, decoder decisions, real attempts, old checkpoint and external
baselines. It does not call this a new model fit.

`refit.py` requires a fresh output directory. `--study statistical`, `--study scm`
and `--study decoder` can be used separately. `scm` also reconstructs the pure-J
and AJ path tables. The scripts in `upstream.tar.xz` are byte-for-byte copies of
the archived scientific source. The runner restores them to the fresh output
tree, checks every source hash and runs their original stage commands there. It leaves this reference component
unchanged. The statistical run uses the original frozen development selection
and re-fits every confirmation replicate; the SCM run repeats the original
420-candidate development search, freezes its selection, and runs confirmation.
The decoder run repeats every nested fit and decoder comparison.

To inspect the original scientific source without starting a fit, add
`--prepare-only` to the refit command. It restores a readable `upstream/` tree
with the same verified input bytes used by fitting.

## What is retained and how it is compressed

| Evidence | Complete rows or cases retained | Default verification | Additional source refit |
|---|---:|---|---|
| E04 statistical | 81,920 rows: 10,240 per each of 8 conditions | Every identity, sign and guard decision; 72 model/condition cells; original bootstrap | All 27 original float64 columns regenerated and fingerprinted |
| E05 common SCM | 11,580 condition rows on 3,860 shared worlds | All three controls, policy gates, repairs/harms and original intervals | Development, confirmation and all 30 original float64 columns |
| E06–E07 fixed paths | 23,160 model/condition rows on those same 3,860 worlds | AJ/J events, intersections, same-sign modulation and original intervals | Both model paths and all 8 original float64 columns |
| E08–E09 measured panels | Complete archived six-model score tables and source combinations | All six models and source contrasts | Uses the parent package's original fitting sources |
| E10 frozen donors | All 168 ordered queries, 21 annotated orientations, measured stratum of 15 | Frozen inference and every donor selection; seven CSV byte hashes | No retraining is part of this diagnostic |
| E12 decoder | All 144 pairs and eight model/decoder combinations | Exact decisions and paired repairs/harms | Complete nested fits and decoder heads |
| E14–E15 independent attempts | 386 relations, 23 relations and the 92-claim family | Reference eligibility, Holm adjustment and undefined accuracy retained | No new biological measurements are invented |
| E16 old checkpoint | All original context-event rows; 228 events on 198 distinct relations | 17 repairs and 211 harms | Frozen-output evidence remains a separate branch |
| E17 external v36 | All 657 Costanzo and 168 Jonikas ordered records | Exact archived scores, reciprocal direction scores, AUC and counts | Original external methods remain in the base package |

The three `ledgers/*.npz.xz` files use lossless column dictionaries, integer
width reduction, boolean bit packing and a reversible identifier template. No
sample, control, outcome or retained column is dropped. Each decoded table has
an exact CSV SHA-256 check. The continuous simulation prediction caches are
reproducible outputs rather than payload: no rounded replacement is stored.
`NUMERIC_CACHE_FINGERPRINTS.json` records their original float64 column hashes;
`refit.py` verifies every retained decision and every original numerical column.
A numerical hash mismatch is reported as a failure, not silently accepted as an
exact match. The release test regenerated all 65 numerical columns exactly.

`core.tar.xz` is a lossless archive of original evidence files. Files already
present in the base package are listed in `BASE_FILE_REFERENCES.json`, restored
by path, and checked by SHA-256 before use. The decoder's identical shared inputs
are restored by the same mechanism. Large donor result tables are recreated in
less than a second in the release environment from the original frozen fits;
their exact original CSV hashes are retained. This removes duplicated caches,
not scientific observations. Irrelevant historical report/build helpers are
excluded; all imported fitting code, lock dependencies and source seals required
by the supported refit commands are retained.

## Verification boundaries

The 10,240 statistical relations, the 3,860 common-SCM worlds and the real-data
panels are different evidence sets. Conditions and reversed orientations are
not added together as independent biological observations. The real 386/23
attempts have no complete independent direction references under their frozen
criteria, so accuracy remains `null`. The original old-checkpoint failure is
retained. D+ interface/representation results (E03/E11) remain historical
aggregate-only reports: the missing original fitter and instance-level records
are explicitly not upgraded to reconstructed evidence.

`validation/RELEASE_FULL_REFIT_AUDIT.json` and `validation/CLEAN_REFIT_REPORT.json`
record release validation. The clean run took 375 seconds in the recorded CPU
environment: statistical confirmation 220 seconds, SCM selection/confirmation
38 seconds, path audit 4 seconds and the decoder nested refit 111 seconds.
Original source timestamps are historical; newly generated
timestamps and archive container headers are not used as numerical identities.
The precise comparison is the decoded all-row decisions, original CSV hashes
where applicable, and original parsed little-endian float64 bytes.
