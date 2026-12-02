"""Replay the v46 review's ATR repeat-direction concordance from sealed scores."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
V46_INPUT_SHA256 = "563d0ac5940f715d54287db76f66bd5e09375ab54e647eb061be7bad5a9dacb9"
METRICS = ("pairs", "both_improved", "both_worsened", "mixed", "tied")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-root", required=True, type=Path,
                        help="Directory containing the v46 Diagnostics/ folder.")
    parser.add_argument("--out", required=True, type=Path, help="Output directory.")
    parser.add_argument("--pair-ledger", action="store_true",
                        help="Also export the two repeat-direction gains for each ATR pair.")
    args = parser.parse_args()
    source = args.base_root / "Diagnostics" / "sealed_inputs.npz"
    if hashlib.sha256(source.read_bytes()).hexdigest() != V46_INPUT_SHA256:
        raise ValueError("The v46 sealed diagnostic input checksum differs.")
    with np.load(source, allow_pickle=False) as data:
        atr = data["study_labels"][data["study"]] == "ATR"
        pair_id = data["pair_id_labels"][data["pair_id"][atr]]
        replicate = data["input_rep"][atr]
        partition = data["partition"][atr]
        observed, synced, separate = [
            data[key][atr] for key in ("observed", "pred_sync", "pred_ind")
        ]
    if not np.isfinite(np.stack([observed, synced, separate])).all():
        raise ValueError("ATR predictions or outcomes are missing.")
    pairs, pair_index = np.unique(pair_id, return_inverse=True)
    if (len(pairs) != 15750 or set(replicate) != {1, 2} or set(partition) != {0, 1}):
        raise ValueError("Unexpected numbers of ATR pairs, replicates or partitions.")
    key = np.ravel_multi_index((replicate-1, partition, pair_index), (2, 2, len(pairs)))
    if not np.all(np.bincount(key, minlength=4*len(pairs)) == 1):
        raise ValueError("Each ATR pair must occur once in every direction and partition.")
    order = np.argsort(key)
    shape = (2, 2, len(pairs))
    targets = observed[order].reshape(shape)
    if not np.array_equal(targets[:, 0], targets[:, 1]):
        raise ValueError("Target measurement differs between the two folds partitions.")
    gain = (observed - separate)**2 - (observed - synced)**2
    first, second = gain[order].reshape(shape).mean(axis=1)
    tied = (first == 0) | (second == 0)
    improving = (first > 0) & (second > 0)
    worsening = (first < 0) & (second < 0)
    mixed = ~(improving | worsening | tied)
    metrics = [len(pairs), improving.sum(), worsening.sum(), mixed.sum(), tied.sum()]
    with (HERE / "review_counts.tsv").open(encoding="utf8") as stream:
        reference = next(row for row in csv.DictReader(stream, delimiter="\t") if row["study"]=="ATR")
    if metrics != [int(reference[name]) for name in METRICS]:
        raise ValueError("Computed counts differ from the v46 review's table.")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "atr_repeat_concordance.tsv").open("w", newline="", encoding="utf8") as stream:
        table = csv.writer(stream, delimiter="\t", lineterminator="\n")
        table.writerow(("study", *METRICS))
        table.writerow(("ATR", *metrics))
    if args.pair_ledger:
        with (args.out / "atr_repeat_pair_gains.tsv").open("w", newline="", encoding="utf8") as stream:
            table = csv.writer(stream, delimiter="\t", lineterminator="\n")
            table.writerow(("pair_id", "gain_input1_target2", "gain_input2_target1", "concordance"))
            classification = np.select([improving, worsening, mixed], ["both_improved","both_worsened","mixed"], default="tied")
            for name, a, b, label in zip(pairs, first, second, classification):
                table.writerow((name, format(a, ".17g"), format(b, ".17g"), label))
    print(f"ATR: {len(pairs):,} pairs, both improved {improving.sum():,}, "
          f"both worsened {worsening.sum():,}, mixed {mixed.sum():,}, tied {tied.sum():,}.")


if __name__ == "__main__":
    main()
