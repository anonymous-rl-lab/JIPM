"""Refit the Jonikas or Costanzo study and check each retained directional result."""
import argparse
import gzip
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile

import pandas as pd

from exchange import jonikas as check_exchange

HERE = Path(__file__).resolve().parent
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1",
           OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", MPLBACKEND="Agg")


def run(log, script, *args):
    with log.open("w") as stream:
        result = subprocess.run([sys.executable, "-B", str(script), *map(str, args)],
                                env=ENV, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{script.name} failed. See {log}\n{log.read_text()[-3000:]}")


def copy(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def check_tables(name, out):
    counts = {}
    exact_text = 0
    with tarfile.open(HERE / f"{name}_tables.tar.xz", "r:xz") as archive:
        for item in archive:
            with archive.extractfile(item) as handle:
                reference_bytes = handle.read()
            path = out / item.name
            output_bytes = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
            exact_text += int(reference_bytes == output_bytes)
            expected = pd.read_csv(io.BytesIO(reference_bytes), float_precision="round_trip")
            actual = pd.read_csv(io.BytesIO(output_bytes), float_precision="round_trip")
            pd.testing.assert_frame_equal(actual, expected, rtol=1e-10, atol=1e-10,
                                          check_exact=False, obj=item.name)
            for col in expected.select_dtypes(exclude=["floating"]):
                pd.testing.assert_series_equal(actual[col], expected[col], check_exact=True,
                                               obj=f"{item.name}/{col}")
            counts[item.name] = len(expected)
    if not counts:
        raise RuntimeError("No reference tables were checked.")
    return counts, exact_text


def curve_study(engine, out, fitted, refit_curves):
    profile = HERE / "curve/profile"
    dest = out / "curve_checks/profile"
    dest.mkdir(parents=True)
    # Use a private copy because the original trainer, optimizer, and independent audit
    # each expect the original on-disk layout for metadata and write their results there.
    pilot = out / "curve_checks/rho_pilot"
    shutil.copytree(HERE / "curve/pilot", pilot)
    for k in ("KEGG.csv", "KEGG.npz"):
        copy(engine / "data/prepared" / k, pilot / "base/PaD/data/prepared" / k)
    baseline = "PaD_predictions.csv"
    copy(engine / "reference/jonikas" / baseline, pilot / "base/PaD/reference/jonikas" / baseline)
    for k in ("PaD_choices.json", baseline):
        copy(fitted / k, pilot / "base/results/jonikas" / k)
    if refit_curves:
        run(out / "curve_fit.log", pilot / "model/fit_curves.py", "--workers", 1)
        run(out / "profile_fit.log", profile / "profile.py", "--source", pilot, "--out", dest, "--workers", 1)
    else:
        for k in ("inner_lock.json", "inner_profile_locked.csv"):
            copy(profile / "results" / k, dest / k)
    run(out / "curve_identity.log", pilot / "audit/independent.py", "--root", pilot)
    run(out / "curve_readout.log", profile / "readout.py", "--source", pilot, "--out", dest)
    audit = out / "case_audit"
    run(out / "position_only.log", HERE / "case_audit/analyze.py", "--pilot", pilot, "--profile",
        dest, "--direction", out, "--out", audit)
    run(out / "spectral_check.log", HERE / "case_audit/verify.py", "--pilot", pilot, "--audit",
        audit, "--paper-engine", engine)


def direction_entry(which, engine, out, native):
    run(out / "entry.log", HERE / "check_direction.py", "--case", which, "--entry",
        HERE / "native_sources", "--engine", engine, "--native", native, "--out", out / "entries")


def run_study(name, engine, out, refit_curves):
    native = out / "native"
    native.mkdir()
    study = engine / "studies/gb37"
    if name == "e3":
        run(out / "fitted.log", study / "replay.py", "jonikas_full", native / "jonikas_full")
        run(out / "layout.log", study / "replay.py", "layout", native / "layout")
        run(out / "joint.log", study / "figure_checks.py", study, "--refit", native / "jblock")
        run(out / "donors.log", HERE / "native_sources/yeast/frozen.py", engine, native / "frozen", name)
        direction_entry("jonikas", engine, out, native)
        fitted = native / "jonikas_full/native/jonikas"
        cert = check_exchange(engine, fitted / "PaD_predictions.csv", out / "entries")
        save(out / "entries/jonikas_acceptance.json", cert)
        curve_study(engine, out, fitted, refit_curves)
    elif name == "e4":
        for task in ("costanzo657", "costanzo47"):
            run(out / (task + ".log"), study / "replay.py", task, native / task)
        direction_entry("costanzo", engine, out, native)
        fitted = native / "costanzo657/native/costanzo"
        run(out / "foldscale.log", HERE / "costanzo_foldscale.py", "--engine", engine,
            "--measurement-adapter", HERE / "native_sources/costanzo_adapter", "--native", fitted,
            "--out", out / "verified_foldscale")
        gate = out / "override_support/results"
        run(out / "gate.log", HERE / "override_support/run.py", "--engine", engine,
            "--native", fitted, "--out", gate)
        run(out / "mask.log", HERE / "override_support/verify.py", "--engine", engine,
            "--results", gate, "--out", gate / "mask_audit.json")
        run(out / "locked.log", HERE / "native_sources/yeast/frozen.py", engine, native / "frozen", name)
        run(out / "cases.log", HERE / "case_audit/costanzo.py", "--direction", out, "--out", out / "case_audit")
        run(out / "k562.log", study / "jurkat/k562/replay_cohort.py", native / "jurkat")
        run(out / "jurkat.log", HERE / "run_jurkat.py", "--study", study / "jurkat", "--out", out / "jurkat_check")
    counts, exact_text = check_tables(name, out)
    receipt = {"status": "PASS", "study": name,
               "retained_csv_tables": len(counts), "csv_text_byte_exact": exact_text, "table_rows": counts,
               "numeric_comparison": {"absolute_tolerance": 1e-10, "relative_tolerance": 1e-10},
               "primary": json.loads((out / "entries/summary.json").read_text())}
    if name == "e3":
        receipt["curve_folds"] = "reoptimized" if refit_curves else "archived fold parameters; independent scores recomputed"
        receipt["curve_diagnostic"] = json.loads((out / "case_audit/summary.json").read_text())
        receipt["curve_crosscheck"] = json.loads((out / "case_audit/verification.json").read_text())
    else:
        receipt["gated_calls"] = json.loads((out / "override_support/results/result.json").read_text())
        receipt["mask_check"] = json.loads((out / "override_support/results/mask_audit.json").read_text())
    save(out / "verification.json", receipt)
    print(f"PASS {name}: {len(counts)} reference tables; per-row measurements, predictions and calls checked.", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True, help="New or empty directory outside the installed release")
    p.add_argument("--study", choices=("e3", "e4", "both"), default="both")
    p.add_argument("--engine", type=Path, help="Already restored engine directory")
    p.add_argument("--root", type=Path, default=HERE.parents[2], help="Release root if no --engine")
    p.add_argument("--refit-curves", action="store_true", help="Additionally repeat the historical CPU PyTorch curve optimizations")
    a = p.parse_args()
    root, out = a.root.resolve(), a.output.resolve()
    if not __debug__ or a.output.is_symlink() or out == root or root in out.parents or (out.exists() and (not out.is_dir() or any(out.iterdir()))):
        p.error("Run Python with assertions enabled; choose a new or empty directory outside the release.")
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out, prefix="tmp_inputs_") as temp:
        if a.engine:
            engine = a.engine.resolve(strict=True)
        else:
            engine = Path(temp) / "engine"
            shutil.copytree(root / "engine", engine)
            run(out / "restore.log", engine / "restore_package.py")
            run(out / "tables.log", engine / "ensure_compact_assets.py", *([] if a.study in ("e3", "both") else ["--tables-only"]))
        for k in ("data/prepared/KEGG.npz", "data/prepared/Costanzo.npz"):
            if not (engine / k).is_file():
                raise FileNotFoundError(f"Hydrated engine is missing {k}")
        selected = ("e3", "e4") if a.study == "both" else (a.study,)
        for name in selected:
            dest = out / name if a.study == "both" else out
            dest.mkdir(exist_ok=True)
            run_study(name, engine, dest, a.refit_curves)
        if a.study == "both":
            save(out / "verification.json", {"status": "PASS", "studies": list(selected)})


if __name__ == "__main__":
    main()
