#!/usr/bin/env python3
"""Build an exact PARPi study increment, or verify its released evidence offline.

Build only after successful full-gate scoring. Verification restores archived
metadata and byte-identical CSV evidence, then calls --offline-rescore. It does
not refit models, reopen raw counts, or reexecute the original unblinding gate.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import lzma
import math
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile


FORMAT = "PaD PARPi exact evidence capsule v1"
ARCHIVE_PREFIX = "PaD/studies/parpi_external_v1"
LIMIT_BYTES = 10_000_000
COMPACT_CODECS = {"PARPi exact CSV ledger v1": "code/compact_evidence.py",
                  "PARPi exact CSV ledger v2": "code/compact_evidence_v2.py"}
METRIC_FILES = ("metrics_by_direction.csv", "metrics_mean_directions.csv",
                "paired_bootstrap_contrasts.csv", "cohort_coverage.csv")
MODEL_SUFFIXES = {".pkl", ".pickle", ".npz", ".npy", ".pyc", ".pyo"}
LONG_CSV_NAMES = {"predictions.csv", "development_predictions.csv"}
REPORT_SUFFIXES = {".html", ".md", ".png", ".svg", ".json"}
VENDOR_SUFFIXES = {".py", ".r", ".c", ".cpp", ".h", ".f", ".f90", ".m",
                   ".sh", ".bash", ".md", ".rst", ".txt", ".json", ".yaml",
                   ".yml", ".toml", ".ini", ".cfg", ".ipynb"}
ENTRYPOINT = '''#!/usr/bin/env python3
"""Restore exact published evidence and rescore it offline; no new fit or gate."""
from pathlib import Path
import runpy
import sys

if __name__ == "__main__":
    program = Path(__file__).resolve().parent / "code/build_capsule.py"
    sys.argv = [str(program), "verify", *sys.argv[1:]]
    runpy.run_path(str(program), run_name="__main__")
'''


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def safe_relative(name):
    if not isinstance(name, str) or not name or "\\" in name or "\x00" in name or ":" in name:
        raise ValueError("Unsafe archive path: " + repr(name))
    value = PurePosixPath(name)
    if not value.parts or value.is_absolute() or any(part in {".", "..", ""} for part in value.parts) or value.as_posix() != name:
        raise ValueError("Unsafe or noncanonical archive path: " + repr(name))
    return value


def safe_path(root, name):
    relative = safe_relative(name)
    root = Path(root).resolve()
    path = root.joinpath(*relative.parts)
    current = root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError("Symlink is not permitted in an evidence path: " + str(current))
    if not path.resolve().is_relative_to(root):
        raise ValueError("Evidence path escapes its root: " + name)
    return path


def verify_file(root, name, specification):
    path = safe_path(root, name)
    expected = specification if isinstance(specification, str) else specification["sha256"]
    if not path.is_file() or sha(path) != expected:
        raise ValueError("Missing or changed evidence: " + name)
    if isinstance(specification, dict) and path.stat().st_size != specification["bytes"]:
        raise ValueError("Evidence size mismatch: " + name)
    return path


def expected_evidence(manifest):
    predictions = set()
    for year in ("2023", "2022"):
        for rep in (1, 2):
            for prefix in ("kernel", "external_converged"):
                predictions.add(f"results/{prefix}_{year}_D{rep}_Y{3-rep}/predictions.csv")
    if len(manifest["prediction_files_from_seal"]) != 8 or set(manifest["prediction_files_from_seal"]) != predictions:
        raise ValueError("Offline manifest must identify all eight final prediction files.")
    targets = {f"parp_data/{year}/scoring_targets/test_targets.csv" for year in ("2023", "2022")}
    direct = {"predictions_frozen.json", "code/score_frozen.py", "code/scoring_spec.json",
              "code/scoring_self_test.json", "parp_data/extract_test_targets.py"}
    direct.update(f"parp_data/{year}/scoring_targets/{name}"
                  for year in ("2023", "2022") for name in ("unblinding_audit.json", "prediction_gate.json"))
    if len(manifest["files_sha256"]) != 19 or set(manifest["files_sha256"]) != predictions | targets | direct:
        raise ValueError("The completed scorer's 19-file release contract is incomplete or changed.")
    return predictions | targets, direct


def validate_compact(root, offline):
    compact = root / "data/compact"
    manifest = read_json(compact / "manifest.json")
    decoder = COMPACT_CODECS.get(manifest.get("format"))
    if decoder is None or manifest.get("decoder", decoder) != decoder:
        raise ValueError("Unknown compact-evidence format or decoder.")
    if not safe_path(root, decoder).is_file():
        raise ValueError("The exact evidence decoder is missing from the capsule.")
    if set(manifest["files"]) != {"metadata.json.xz", "predictions.bin.xz"}:
        raise ValueError("Unexpected compact-evidence streams.")
    for name, specification in manifest["files"].items():
        verify_file(compact, name, specification)
    with lzma.open(compact / "metadata.json.xz", "rb") as handle:
        data = handle.read(128 * 1024 * 1024 + 1)
    if len(data) > 128 * 1024 * 1024:
        raise ValueError("Compact metadata exceeds the fixed study's safety bound.")
    metadata = json.loads(data)
    if metadata.get("format") != manifest["format"]:
        raise ValueError("Compact metadata and decoder format disagree.")
    encoded, _ = expected_evidence(offline)
    if (set(metadata["files"]) != encoded or len(metadata["prediction_files"]) != 8
            or {row["path"] for row in metadata["prediction_files"]} != set(offline["prediction_files_from_seal"])
            or set(metadata["target_files"]) != encoded - set(offline["prediction_files_from_seal"])
            or metadata["seal_sha256"] != offline["original_prediction_seal_sha256"]):
        raise ValueError("Compact metadata differs from the released evidence contract.")
    for name, specification in metadata["files"].items():
        safe_relative(name)
        if specification["sha256"] != offline["files_sha256"][name] or specification["bytes"] < 0:
            raise ValueError("Compact CSV contract changed: " + name)
    return manifest


def ignored(path):
    return any(part in {".git", "__pycache__", ".pytest_cache", ".mypy_cache"} for part in path.parts) or path.name.endswith((".tmp", "~"))


def tree_files(root, relative):
    directory = root / relative
    if directory.is_dir():
        for path in sorted(directory.rglob("*")):
            if path.is_file() and not ignored(path.relative_to(root)):
                if path.is_symlink() or not path.resolve().is_relative_to(root):
                    raise ValueError("Release source must be a regular in-root file: " + str(path))
                yield path


def static_files(root):
    found = set()
    for directory in ("code", "external_models", "external_convergence", "protocol", "audits", "docs"):
        found.update(path for path in tree_files(root, directory) if path.suffix.lower() not in MODEL_SUFFIXES)
    for path in tree_files(root, "external_sources"):
        if path.suffix.lower() in VENDOR_SUFFIXES or path.name.upper().startswith(("LICENSE", "COPYING", "NOTICE")) or path.name in {"Makefile", "Dockerfile"}:
            found.add(path)
    found.update(path for path in tree_files(root, "parp_data/rna") if path.suffix.lower() in {".csv", ".json"})
    for directory in ("references/input_audits", "refs/input_audits", "provenance"):
        found.update(path for path in tree_files(root, directory) if path.suffix.lower() in {".json", ".sha256"})
    for directory in ("report", "figures"):
        found.update(path for path in tree_files(root, directory)
                     if path.suffix.lower() in REPORT_SUFFIXES
                     and not any(part in {"tmp", "temp", "_tmp", ".tmp"} for part in path.relative_to(root / directory).parts))
    found.update(path for path in (root / "parp_data").glob("*.py") if path.is_file())
    for year in ("2023", "2022"):
        found.add(root / f"parp_data/t0_{year}/t0_qc_audit.json")
    for name in ("raw/PARPi_download_manifest.json", "raw/RNA_HGNC_download_manifest.json",
                 "freeze_protocol.py", "run_external.py", "run_external_converged.py",
                 "requirements.txt", "SOURCES.md", "README.md", "REPORT.md"):
        path = root / name
        if not path.is_file():
            raise ValueError("Required release source is not ready: " + name)
        found.add(path)
    return sorted(found)


def write_metadata_archive(root, stage, paths):
    records = {}
    with lzma.open(stage / "metadata.tar.xz", "wb", preset=9 | lzma.PRESET_EXTREME) as compressed:
        with tarfile.open(fileobj=compressed, mode="w|", format=tarfile.PAX_FORMAT) as archive:
            for source in paths:
                name = source.relative_to(root).as_posix()
                safe_relative(name)
                data = source.read_bytes()
                records[name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                entry = tarfile.TarInfo(name)
                entry.size = len(data)
                entry.mtime, entry.mode, entry.uid, entry.gid = 0, 0o644, 0, 0
                entry.uname = entry.gname = ""
                archive.addfile(entry, io.BytesIO(data))
    manifest = {"format": "exact runtime records tar v1", "files": records,
                "file_count": len(records), "total_uncompressed_bytes": sum(x["bytes"] for x in records.values()),
                "scope": "Historical runtime records and logs, restored unchanged; not fresh fit completion"}
    write_json(stage / "metadata_manifest.json", manifest)
    return records


def restore_metadata(root):
    manifest = read_json(root / "metadata_manifest.json")
    expected = manifest["files"]
    if manifest["format"] != "exact runtime records tar v1" or len(expected) != manifest["file_count"]:
        raise ValueError("Invalid runtime metadata manifest.")
    if sum(item["bytes"] for item in expected.values()) != manifest["total_uncompressed_bytes"]:
        raise ValueError("Runtime metadata total is inconsistent.")
    seen = set()
    with tarfile.open(root / "metadata.tar.xz", mode="r:xz") as archive:
        for member in archive:
            name = member.name
            safe_relative(name)
            if (member.type not in {tarfile.REGTYPE, tarfile.AREGTYPE} or member.linkname
                    or name not in expected or name in seen or not name.startswith(("results/", "logs/"))):
                raise ValueError("Unexpected, duplicate, or non-regular metadata member: " + name)
            specification = expected[name]
            if member.size != specification["bytes"]:
                raise ValueError("Tar member size differs from its manifest: " + name)
            target = safe_path(root, name)
            if target.exists():
                raise ValueError("Metadata restore would overwrite an existing file: " + name)
            target.parent.mkdir(parents=True, exist_ok=True)
            stream = archive.extractfile(member)
            if stream is None:
                raise ValueError("Cannot read metadata member: " + name)
            digest, copied = hashlib.sha256(), 0
            with stream, target.open("xb") as output:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    copied += len(block)
                    if copied > member.size:
                        raise ValueError("Tar member exceeded its declared size: " + name)
                    digest.update(block)
                    output.write(block)
            if copied != member.size or digest.hexdigest() != specification["sha256"]:
                raise ValueError("Restored runtime metadata failed SHA256: " + name)
            seen.add(name)
    if seen != set(expected):
        raise ValueError("Runtime metadata archive omitted declared files.")
    return {"status": "PASS", "files_restored": len(seen), "all_file_sha256_exact": True}


def run(argv, cwd):
    subprocess.run([sys.executable, *map(str, argv)], cwd=cwd, check=True)


def build(root, output):
    root, output = root.resolve(), output.resolve()
    if any(path.exists() for path in (output, output.with_suffix(".build.json"), output.with_suffix(".sha256"))):
        raise ValueError("Choose a new output path; existing releases are preserved.")
    offline_path = (root / "results/frozen_scores/offline_rescore_manifest.json").resolve()
    offline = read_json(offline_path)
    if offline["status"] != "released_frozen_scoring_inputs_not_a_new_gate":
        raise ValueError("A completed full-gate scoring manifest is required.")
    encoded, direct = expected_evidence(offline)
    for name, digest in offline["files_sha256"].items():
        verify_file(root, name, digest)
    completion = read_json(offline_path.parent / "scoring_completion.json")
    if (completion.get("status") != "PASS" or completion.get("run_mode") != "full_gate_scoring"
            or completion.get("original_gate_reexecuted") is not True
            or completion.get("prediction_seal_sha256") != offline["original_prediction_seal_sha256"]):
        raise ValueError("The original full-gate score has not completed.")
    for name, digest in completion["outputs_sha256"].items():
        verify_file(offline_path.parent, name, digest)
    files = static_files(root)
    runtime, omitted = [], []
    for directory in ("results", "logs"):
        for path in tree_files(root, directory):
            name = path.relative_to(root).as_posix()
            if path.suffix.lower() in MODEL_SUFFIXES or path.name in LONG_CSV_NAMES:
                omitted.append({"path": name, "bytes": path.stat().st_size,
                                "reason": "exact CSV in compact ledger" if name in encoded else "regenerable fit or development artifact"})
            else:
                runtime.append(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="parpi_capsule_", dir=output.parent) as temporary:
        stage = Path(temporary) / "study"
        stage.mkdir()
        source_hashes = {}

        def copy_source(source, name=None):
            relative = name or source.relative_to(root).as_posix()
            destination = safe_path(stage, relative)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                if sha(destination) != sha(source):
                    raise ValueError("Release file collision: " + relative)
            else:
                shutil.copyfile(source, destination)
            source_hashes[str(source)] = sha(source)

        for source in files:
            copy_source(source)
        for name in sorted(direct):
            copy_source(safe_path(root, name), name)
        for year in ("2023", "2022"):
            # prepare_refit.py uses this canonical small reference location.
            reference = stage / f"references/input_audits/{year}.json"
            if not reference.exists():
                copy_source(root / f"parp_data/{year}/data/access_audit.json",
                            f"references/input_audits/{year}.json")
        copy_source(offline_path, "offline_rescore_manifest.json")
        entry = root / "verify_release.py"
        if entry.is_file():
            copy_source(entry)
        else:
            (stage / "verify_release.py").write_text(ENTRYPOINT)
        run([root / "code/compact_evidence_v2.py", "pack", "--root", root,
             "--output", stage / "data/compact"], root)
        compact = validate_compact(stage, offline)
        records = write_metadata_archive(root, stage, runtime)
        for name, specification in records.items():
            verify_file(root, name, specification)
        for source, digest in source_hashes.items():
            if sha(source) != digest:
                raise ValueError("Source changed during release construction: " + source)
        for name, digest in offline["files_sha256"].items():
            verify_file(root, name, digest)
        inventory = {path.relative_to(stage).as_posix(): {"bytes": path.stat().st_size, "sha256": sha(path)}
                     for path in sorted(stage.rglob("*")) if path.is_file()}
        manifest = {"format": FORMAT, "created_utc": now(), "archive_prefix": ARCHIVE_PREFIX,
                    "files": inventory, "offline_input_files": 19, "encoded_csv_files": 10,
                    "prediction_rows": compact["prediction_rows"],
                    "compact_evidence_format": compact["format"],
                    "compact_evidence_decoder": COMPACT_CODECS[compact["format"]],
                    "precision": "All original prediction and target CSV bytes must match original SHA256; no rounding, row selection or model removal",
                    "original_prediction_seal_sha256": offline["original_prediction_seal_sha256"],
                    "offline_manifest_sha256": sha(stage / "offline_rescore_manifest.json"),
                    "metadata_files": len(records), "omitted_regenerable_files": omitted,
                    "vendor_pdfs_included": False, "original_gate_reexecution_supported_offline": False,
                    "builder_environment": {"python": platform.python_version(), "platform": platform.platform()},
                    "verification": "Use verify_release.py with a new --output directory; it restores exact evidence and calls --offline-rescore"}
        write_json(stage / "capsule_manifest.json", manifest)
        temporary_zip = Path(temporary) / "increment.zip"
        with zipfile.ZipFile(temporary_zip, "w", allowZip64=True) as archive:
            for path in sorted(stage.rglob("*")):
                if not path.is_file():
                    continue
                relative = path.relative_to(stage).as_posix()
                safe_relative(relative)
                entry = zipfile.ZipInfo(ARCHIVE_PREFIX + "/" + relative, date_time=(1980, 1, 1, 0, 0, 0))
                entry.external_attr = 0o100644 << 16
                entry.compress_type = zipfile.ZIP_STORED if path.suffix == ".xz" else zipfile.ZIP_DEFLATED
                archive.writestr(entry, path.read_bytes(), compresslevel=9)
        os.link(temporary_zip, output)
        size = output.stat().st_size
        report = {"status": "PASS_SIZE_LIMIT" if size < LIMIT_BYTES else "OVERSIZE_NO_LOSSY_FALLBACK",
                  "output": str(output), "bytes": size, "limit_exclusive_bytes": LIMIT_BYTES,
                  "sha256": sha(output), "archive_prefix": ARCHIVE_PREFIX,
                  "file_count": len(inventory) + 1, "runtime_records_preserved": len(records),
                  "compact_prediction_rows": compact["prediction_rows"],
                  "exact_csv_files": 10, "offline_input_files": 19,
                  "original_prediction_seal_sha256": offline["original_prediction_seal_sha256"],
                  "offline_verification_executed": False,
                  "scope": "New study increment only; existing v7 files are untouched"}
        write_json(output.with_suffix(".build.json"), report)
        output.with_suffix(".sha256").write_text(report["sha256"] + "  " + output.name + "\n")
        print(json.dumps(report, indent=2))
        return 0 if size < LIMIT_BYTES else 2


def compare_metric_csv(original, recalculated):
    exact = sha(original) == sha(recalculated)
    if exact:
        return {"byte_exact": True, "numeric_tolerance_match": True, "maximum_abs_numeric_difference": 0.0}
    maximum = 0.0
    with original.open(newline="") as left, recalculated.open(newline="") as right:
        a, b = list(csv.reader(left)), list(csv.reader(right))
    if len(a) != len(b) or not a or a[0] != b[0]:
        return {"byte_exact": False, "numeric_tolerance_match": False, "reason": "row count or header differs"}
    for row_a, row_b in zip(a, b):
        if len(row_a) != len(row_b):
            return {"byte_exact": False, "numeric_tolerance_match": False, "reason": "column count differs"}
        for value_a, value_b in zip(row_a, row_b):
            if value_a == value_b:
                continue
            try:
                number_a, number_b = float(value_a), float(value_b)
            except ValueError:
                return {"byte_exact": False, "numeric_tolerance_match": False, "reason": "nonnumeric cell differs"}
            if not (math.isfinite(number_a) and math.isfinite(number_b)
                    and math.isclose(number_a, number_b, rel_tol=1e-12, abs_tol=1e-12)):
                return {"byte_exact": False, "numeric_tolerance_match": False, "reason": "numeric cell exceeds tolerance"}
            maximum = max(maximum, abs(number_a - number_b))
    return {"byte_exact": False, "numeric_tolerance_match": True,
            "maximum_abs_numeric_difference": maximum, "relative_tolerance": 1e-12, "absolute_tolerance": 1e-12}


def verify_release(root, output, threads, allow_tolerance):
    root, output = root.resolve(), output.resolve()
    if root == output or (output.exists() and (not output.is_dir() or any(output.iterdir()))):
        raise ValueError("Verification needs a new or empty --output directory distinct from the capsule.")
    manifest = read_json(root / "capsule_manifest.json")
    if manifest["format"] != FORMAT or manifest["archive_prefix"] != ARCHIVE_PREFIX:
        raise ValueError("Unexpected release capsule format.")
    for name, specification in manifest["files"].items():
        verify_file(root, name, specification)
    offline = read_json(root / "offline_rescore_manifest.json")
    if sha(root / "offline_rescore_manifest.json") != manifest["offline_manifest_sha256"]:
        raise ValueError("Offline scorer manifest differs from the capsule manifest.")
    encoded, direct = expected_evidence(offline)
    for name in direct:
        verify_file(root, name, offline["files_sha256"][name])
    compact_manifest = validate_compact(root, offline)
    output.mkdir(parents=True, exist_ok=True)
    for name in manifest["files"]:
        destination = safe_path(output, name)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with safe_path(root, name).open("rb") as source, destination.open("xb") as target:
            shutil.copyfileobj(source, target)
    shutil.copyfile(root / "capsule_manifest.json", output / "capsule_manifest.json")
    metadata = restore_metadata(output)
    run([output / COMPACT_CODECS[compact_manifest["format"]], "restore", "--capsule", output / "data/compact",
         "--output", output], output)
    for name, digest in offline["files_sha256"].items():
        verify_file(output, name, digest)
    restored = read_json(output / "compact_restoration_audit.json")
    if restored.get("status") != "PASS" or set(restored["exact_files"]) != encoded:
        raise ValueError("All ten original CSVs must be reconstructed exactly.")
    run([output / "code/score_frozen.py", "--offline-rescore", "--root", output,
         "--offline-manifest", output / "offline_rescore_manifest.json",
         "--output", output / "rescored", "--threads", threads], output)
    score = read_json(output / "rescored/scoring_completion.json")
    if (score.get("status") != "PASS" or score.get("run_mode") != "offline_release_rescoring"
            or score.get("original_gate_reexecuted") is not False):
        raise ValueError("Offline scoring did not complete in the required released-evidence mode.")
    comparisons = {name: compare_metric_csv(output / "results/frozen_scores" / name, output / "rescored" / name)
                   for name in METRIC_FILES}
    exact = all(item["byte_exact"] for item in comparisons.values())
    numerical = all(item["numeric_tolerance_match"] for item in comparisons.values())
    if exact:
        status, code = "PASS_BYTE_EXACT_RESCORING", 0
    elif numerical:
        status = "NUMERIC_TOLERANCE_MATCH_NOT_BYTE_EXACT"
        code = 0 if allow_tolerance else 2
    else:
        status, code = "FAIL_PUBLISHED_METRIC_COMPARISON", 2
    report = {"status": status, "created_utc": now(), "output": str(output),
              "capsule_manifest_sha256": sha(root / "capsule_manifest.json"),
              "compact_evidence_format": compact_manifest["format"],
              "csv_evidence_byte_exact": True, "original_csv_files_checked": len(encoded),
              "all_19_offline_input_sha256_exact": True, "metadata_restoration": metadata,
              "metric_comparisons": comparisons, "metric_byte_exact": exact,
              "numeric_tolerance_explicitly_accepted": bool(allow_tolerance and not exact and numerical),
              "numeric_difference_cause_inferred": False,
              "builder_environment": manifest.get("builder_environment"),
              "verification_environment": {"python": platform.python_version(), "platform": platform.platform(),
                                           "numerical_versions": score.get("versions")},
              "models_refitted": False, "original_gate_reexecuted": False,
              "independent_blind_evaluation": False,
              "scope": "Restore and rescore unchanged released evidence; never a new fit or original-gate replay"}
    write_json(output / "release_verification.json", report)
    print(json.dumps(report, indent=2))
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    package = Path(__file__).resolve().parents[1]
    builder = commands.add_parser("build", help="Run only after full-gate scoring has completed")
    builder.add_argument("--root", type=Path, default=package)
    builder.add_argument("--output", type=Path, required=True)
    checker = commands.add_parser("verify", help="Restore exact CSVs and rescore released evidence offline")
    checker.add_argument("--root", type=Path, default=package)
    checker.add_argument("--output", type=Path, required=True)
    checker.add_argument("--threads", type=int, default=2)
    checker.add_argument("--allow-numeric-tolerance", action="store_true",
                         help="Explicitly accept metric-only 1e-12 differences; evidence CSV SHA256 must still be exact")
    args = parser.parse_args()
    if args.command == "build":
        result = build(args.root, args.output)
    else:
        if args.threads < 1:
            raise ValueError("--threads must be positive")
        result = verify_release(args.root, args.output, args.threads, args.allow_numeric_tolerance)
    raise SystemExit(result)


if __name__ == "__main__":
    main()
