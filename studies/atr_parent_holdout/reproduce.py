"""Verify, rescore or refit the ATR parent-coverage comparison."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
THREAD_ENV = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                  MKL_NUM_THREADS="1", BLIS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
                  PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg")


def digest(path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def run(script, *arguments):
    subprocess.run([sys.executable, "-B", str(script), *map(str, arguments)], env=THREAD_ENV, check=True)


def prepare_atr_inputs(release, work):
    """Reconstruct the shared measured inputs from the canonical ATR study."""
    base = release / "base"
    trainer = base / "trio/atr/reproduce.py"
    if not trainer.is_file():
        raise FileNotFoundError("Expected base/trio/atr/reproduce.py under --release-root.")
    source = work / "source"
    run(trainer, "--base", base, "--output", source, "--prepare-only")
    return source


def make_splits(source, work):
    original = json.loads((HERE / "source_sha256.json").read_text())
    for name, expected in original.items():
        if name == "data/all_targets_FOR_SCORING.csv":
            continue
        if digest(source / name) != expected:
            raise ValueError("Original training input mismatch: " + name)
    prepared = work / "prepared"
    mapping = HERE / "engine/atr_rna_maps.csv"
    run(HERE / "splits/build_splits.py", "--source", source, "--maps", mapping, "--out", work)
    lock = json.loads((HERE / "splits/split_lock.json").read_text())
    if json.loads((work / "splits/split_lock.json").read_text()) != lock:
        raise ValueError("Regenerated split lock differs from the registered protocol.")
    for name, expected in lock["split_sha256"].items():
        if digest(work / name) != expected:
            raise ValueError("Split input mismatch: " + name)
    run(HERE / "splits/attach_training_labels.py", "--source", source, "--out", work)
    # Only pre-outcome features reside in the trainer's input directory.
    (prepared / "data").mkdir()
    for filename in ["eligible_features.csv", "gene_quality.csv", "gene_expression.npz"]:
        shutil.copy2(source / "data" / filename, prepared / "data" / filename)
    (prepared / "code").mkdir()
    for name in ["atr_core.py", "fit_sensitivity.py"]:
        shutil.copy2(HERE / "engine" / name, prepared / "code" / name)
    run(HERE / "audit/check_isolation.py", "--source", source, "--prepared", prepared,
        "--maps", mapping, "--output", work / "split_isolation.json")
    return prepared


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["verify", "replay", "splits", "refit", "figure"])
    p.add_argument("--work", type=Path)
    inputs = p.add_mutually_exclusive_group()
    inputs.add_argument("--release-root", dest="release_root", type=Path,
                        help="Repository root containing base/ (defaults to this repository).")
    inputs.add_argument("--source", type=Path, help="Previously prepared ATR input root")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    for name, expected in json.loads((HERE / "SHA256.json").read_text()).items():
        if digest(HERE / name) != expected:
            raise ValueError("Changed archive member: " + name)
    if args.mode == "verify":
        print("All bundled SHA256 entries passed.")
        return
    if not args.work or min(args.workers, args.threads)<1:
        p.error("Set --work to a fresh directory and use positive thread and worker counts.")
    work = args.work.resolve()
    if work.exists() and (not work.is_dir() or any(work.iterdir())):
        p.error("--work must be a new or empty directory.")
    work.mkdir(parents=True, exist_ok=True)
    if args.mode == "figure":
        run(HERE / "figures/plot_atr_holdout.py", "--results", HERE / "results",
            "--pdf", work / "JIPM_ATR_Parent_Holdout.pdf")
        return
    sealed = HERE / "sealed/fits_and_targets.npz"
    if args.mode in ["splits", "refit"]:
        if args.source:
            source = args.source.resolve()
        else:
            release = args.release_root.resolve() if args.release_root else HERE.parents[1]
            source = prepare_atr_inputs(release, work)
        prepared = make_splits(source, work)
        if args.mode == "splits":
            return
        fits = work / "fits"
        run(HERE / "engine/train.py", "--prepared", prepared, "--out", fits,
            "--workers", args.workers, "--threads", args.threads)
        run(HERE / "audit/check_fits.py", "--prepared", prepared, "--source", source,
            "--original-trainer", HERE.parent / "correspondence/atr/fair/fit_sensitivity.py",
            "--maps", HERE / "engine/atr_rna_maps.csv", "--fits", fits, "--output", work / "fits_audit.json")
        # Load the official scoring key only after all trained forecasts have been sealed.
        score_key = "data/all_targets_FOR_SCORING.csv"
        if digest(source / score_key) != json.loads((HERE / "source_sha256.json").read_text())[score_key]:
            raise ValueError("Original scoring key changed.")
        run(HERE / "audit/check_prediction.py", "--prepared", prepared, "--fits", fits,
            "--maps", HERE / "engine/atr_rna_maps.csv", "--output", work / "prediction_sentinel.json")
        run(HERE / "audit/check_prediction.py", "--prepared", prepared, "--fits", fits,
            "--maps", HERE / "engine/atr_rna_maps.csv", "--split", "b1_unseen", "--mapping", "perm01",
            "--rep", "2", "--output", work / "prediction_sentinel_permutation.json")
        sealed = work / "refit_and_targets.npz"
        run(HERE / "scoring/score.py", "collect", "--prepared", prepared, "--fits", fits,
            "--targets", source / "data/all_targets_FOR_SCORING.csv", "--out", sealed)
    run(HERE / "scoring/score.py", "replay", "--archive", sealed, "--out", work / "results", "--draws", "2000")
    if args.mode == "replay":
        checks = json.loads((HERE / "results/replay_checksums.json").read_text())
        for name, expected in checks.items():
            if digest(work / "results" / name) != expected:
                raise ValueError(f"Archived output checksum differs after replay: {name}")
        print("Published score tables and full pair ledger reproduced byte-for-byte.")
        return

    # Fresh fits may vary with the numerical stack. Compare their full ledger to
    # the sealed forecasts, without shipping an additional copy of that ledger.
    reference_dir = work / "reference"
    run(HERE / "scoring/score.py", "replay", "--archive", HERE / "sealed/fits_and_targets.npz",
        "--out", reference_dir, "--draws", "0")
    compare(work / "results", reference_dir / "paired_ledger.tsv.gz")


def compare(output, ledger):
    import numpy as np
    import pandas as pd
    refs = [HERE / "results" / name for name in ("block_mse.tsv", "mapping_mse.tsv", "paired_effects.tsv")]
    refs.append(ledger)
    for ref in refs:
        a, b = [pd.read_csv(path, sep="\t", float_precision="round_trip") for path in (ref, output / ref.name)]
        if a.shape != b.shape or list(a.columns) != list(b.columns):
            raise ValueError(f"Table layout changed: {ref.name}")
        for field in a.columns:
            if a[field].dtype.kind in "biuf":
                np.testing.assert_allclose(a[field], b[field], rtol=1e-7, atol=1e-8, equal_nan=True,
                                           err_msg=f"{ref.name}/{field}")
            elif not a[field].equals(b[field]):
                raise ValueError(f"{ref.name}/{field} differs")
        print(f"Verified {ref.name}: {len(a)} rows")


if __name__ == "__main__":
    main()
