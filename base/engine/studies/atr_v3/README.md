# ATR measurement inputs and reference scores

The native ATR job is available through the top-level `base atr` command. It refits all twenty outer jobs. The `data` directory supplies the original target tables, split definitions, reference training configurations, and the three cross-validation score columns consumed by the current paper and correspondence checks. The original source identities and coordinate definitions are documented in `SOURCES.md`.

`codec.Ledger` reconstructs the original measurements and split files, verifies their source digests, and yields the additive, joint and PaD predictions for each of the twenty reciprocal-repeat jobs. Each column preserves the original scorer's float64 values. The output generated with the original `%.17g` reference format is SHA-256 verified per job. The paper's scoring and refitting programs use the original row order, configuration, and library versions.
