#!/usr/bin/env python3
"""Run the complete, disclosed reproduction in an input-only fresh workspace.

First run code/prepare_refit.py. This driver never installs historical fitted
models, completions, prediction seals, or scoring targets as fresh results.
The inherited numerical amendment is preserved as provenance; its reproduction
copy changes only completion digests, creation time, and the reproduction label.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time


PROTOCOL_SHA256 = "33410b29e2e5734a9c628279ff56eddb352bba81f50d061819ac16f9fc743a05"
AMENDMENT_NAME = "optimization_amendment_01.json"
AMENDMENT_HASH_TOKEN = "<REPRODUCTION_AMENDMENT_SHA256>"
ALLOWED_AMENDMENT_CHANGES = {"original_run_completion_sha256", "created_utc", "status"}
YEARS = ("2023", "2022")
REPS = (1, 2)


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def verify_hash(path, expected):
    path = Path(path)
    if not path.is_file() or sha(path) != expected:
        raise ValueError("Missing or changed file: " + str(path))


def assert_no_scoring_targets(root):
    # Even an empty scoring_targets directory signals a non-fresh workspace.
    found = next(root.rglob("scoring_targets"), None)
    if found is not None:
        raise ValueError("Refusing a workspace containing scoring_targets: " + str(found))


def command_plan(root, external_jobs, python=None):
    """Return commands without running them or changing the workspace."""
    python = python or sys.executable
    phases = []

    def add(name, script, *arguments):
        phases.append({"name": name, "kind": "command",
                       "argv": [python, str(root / script), *map(str, arguments)]})

    add("kernel_equivalence", "code/validate_kernel_equivalence.py")
    for year in YEARS:
        for rep in REPS:
            add(f"kernel_{year}_D{rep}_Y{3-rep}", "code/run_kernel.py",
                "--batch", year, "--rep", rep, "--threads", 2)
    add("external_original", "run_external.py", "--root", root,
        "--years", *YEARS, "--reps", *REPS, "--jobs", external_jobs)
    phases.append({"name": "reproduction_amendment", "kind": "amendment",
                   "description": "Preserve the inherited amendment and update only fresh original-completion digests, created_utc, and reproduction status"})
    add("external_converged", "run_external_converged.py", "--root", root,
        "--years", *YEARS, "--reps", *REPS, "--jobs", external_jobs,
        "--amendment-sha256", AMENDMENT_HASH_TOKEN)
    add("seal_predictions", "code/seal_predictions.py", "--root", root)
    for year in YEARS:
        add("extract_test_targets_" + year, "parp_data/extract_test_targets.py",
            "--root", root, "--batch", year,
            "--output", root / "parp_data" / year / "scoring_targets")
    add("score_frozen", "code/score_frozen.py", "--score", "--root", root,
        "--output", root / "results/frozen_scores")
    return phases


def preflight(root, phases):
    if sys.flags.optimize:
        raise ValueError("Use ordinary Python without -O; downstream scientific assertions are required.")
    if not root.is_dir():
        raise ValueError("Fresh workspace does not exist; run code/prepare_refit.py first.")
    verify_hash(root / "code/refit_all.py", sha(__file__))
    assert_no_scoring_targets(root)
    for name in ("predictions_frozen.json", "reproduction_run.json"):
        if (root / name).exists():
            raise ValueError("Use a new prepared workspace; an existing run artifact was found: " + name)
    results = root / "results"
    if results.exists() and any(results.iterdir()):
        raise ValueError("Fresh full refit requires an empty results directory; existing results are preserved.")
    provenance = root / "provenance/optimization_amendment_01.original.json"
    if provenance.exists():
        raise ValueError("A reproduction has already initialized this workspace: " + str(provenance))
    rebuilt_path = root / "input_rebuild_audit.json"
    if not rebuilt_path.is_file():
        raise ValueError("Missing input_rebuild_audit.json; use code/prepare_refit.py first.")
    rebuilt = read_json(rebuilt_path)
    if (rebuilt.get("status") != "PASS" or rebuilt.get("fresh_fitting_has_run") is not False
            or rebuilt.get("historical_completions_installed") is not False):
        raise ValueError("The preparation audit does not describe a verified input-only fresh workspace.")
    protocol_path = root / "protocol/experiment_protocol.json"
    verify_hash(protocol_path, PROTOCOL_SHA256)
    protocol = read_json(protocol_path)
    if rebuilt.get("protocol_sha256") != PROTOCOL_SHA256:
        raise ValueError("Preparation used a different scientific protocol.")
    protocol_seal = protocol_path.with_suffix(".sha256")
    if not protocol_seal.is_file() or protocol_seal.read_text().split()[0] != PROTOCOL_SHA256:
        raise ValueError("The original scientific protocol seal is missing or different.")
    for relative, expected in protocol["inputs_sha256"].items():
        verify_hash(root / relative, expected)
    for year in YEARS:
        batch = rebuilt["batches"][year]
        if not batch.get("all_scientific_inputs_byte_identical") or batch.get("heldout_drug_double_numeric_fields_parsed") != 0:
            raise ValueError("Input reconstruction is not exact and target-restricted for " + year)
        data = root / "parp_data" / year / "data"
        access = read_json(data / "access_audit.json")
        if (access.get("protocol_sha256") != PROTOCOL_SHA256
                or access.get("heldout_drug_double_numeric_fields_parsed") != 0
                or access.get("heldout_target_file_created") is not False):
            raise ValueError("Training inputs have an invalid target-access audit for " + year)
        if access["output_sha256"] != batch["output_sha256"]:
            raise ValueError("Prepared input manifests disagree for " + year)
        for name, expected in access["output_sha256"].items():
            verify_hash(data / name, expected)
    inherited_path = root / "protocol" / AMENDMENT_NAME
    inherited_bytes = inherited_path.read_bytes()
    inherited = json.loads(inherited_bytes)
    if inherited.get("parent_protocol_sha256") != PROTOCOL_SHA256:
        raise ValueError("Numerical amendment has a different scientific parent.")
    if "REPRODUCTION" in str(inherited.get("status", "")).upper():
        raise ValueError("Start from the published amendment, not a previously rewritten reproduction amendment.")
    for relative, expected in inherited["implementation_sha256"].items():
        verify_hash(root / relative, expected)
    validation = inherited["validation_report"]
    verify_hash(root / validation["path"], validation["sha256"])
    if not validation.get("all_checks_passed") or not read_json(root / validation["path"]).get("all_checks_passed"):
        raise ValueError("Inherited whitening validation did not pass.")
    adapter = read_json(root / "external_models/ADAPTER_MANIFEST.json")
    for item in adapter["files"]:
        verify_hash(root / "external_models" / item["path"], item["sha256"])
    for name in ("validation_report.json", "validation_report_pre_real.json"):
        if read_json(root / "external_models" / name).get("all_checks_passed") is not True:
            raise ValueError("External adapter verification is missing or failed: " + name)
    score_source_sha = sha(root / "code/score_frozen.py")
    score_spec = read_json(root / "code/scoring_spec.json")
    score_test = read_json(root / "code/scoring_self_test.json")
    if (score_spec.get("status") != "frozen_before_target_unblinding"
            or score_spec.get("test_target_values_read") != 0
            or score_spec.get("test_target_files_absent_at_freeze") is not True
            or score_spec.get("protocol_sha256") != PROTOCOL_SHA256
            or score_spec.get("score_code_sha256") != score_source_sha
            or score_test.get("status") != "PASS"
            or score_test.get("score_code_sha256") != score_source_sha):
        raise ValueError("The inherited scoring specification or synthetic self-test is invalid.")
    for relative, expected in score_spec["current_input_sha256"].items():
        verify_hash(root / relative, expected)
    inherited_seal = inherited_path.with_suffix(".sha256")
    if inherited_seal.exists() and inherited_seal.read_text().split()[0] != sha(inherited_path):
        raise ValueError("Inherited numerical-amendment sidecar does not match its JSON.")
    for phase in phases:
        if phase["kind"] == "command" and not Path(phase["argv"][1]).is_file():
            raise ValueError("Required packaged entry point is missing: " + phase["argv"][1])
    return inherited_bytes, inherited


def verify_original_runs(root):
    digests = {}
    for year in YEARS:
        for rep in REPS:
            directory = root / "results" / f"external_{year}_D{rep}_Y{3-rep}"
            path = directory / "completion.json"
            completion = read_json(path)
            if (completion.get("complete") is not True
                    or completion.get("protocol_sha256") != PROTOCOL_SHA256
                    or completion.get("no_heldout_target_files_opened") is not True
                    or completion.get("no_heldout_scores_computed") is not True):
                raise ValueError("Fresh original external run did not complete cleanly: " + str(path))
            for relative, expected in completion["outputs_sha256"].items():
                verify_hash(directory / relative, expected)
            digests[str(path.relative_to(root))] = sha(path)
    return digests


def write_reproduction_amendment(root, inherited_bytes, inherited):
    assert_no_scoring_targets(root)
    path = root / "protocol" / AMENDMENT_NAME
    original_sha = hashlib.sha256(inherited_bytes).hexdigest()
    verify_hash(path, original_sha)
    for relative, expected in inherited["implementation_sha256"].items():
        verify_hash(root / relative, expected)
    original_copy = root / "provenance/optimization_amendment_01.original.json"
    verify_hash(original_copy, original_sha)
    replacement = copy.deepcopy(inherited)
    replacement["original_run_completion_sha256"] = verify_original_runs(root)
    replacement["created_utc"] = now()
    replacement["status"] = (
        "REPRODUCTION ONLY: fresh refit under the inherited scientific protocol and implementation; "
        "not a new independent blind evaluation. Historical optimization rationale is retained unchanged."
    )
    changed = {key for key in inherited.keys() | replacement.keys()
               if inherited.get(key) != replacement.get(key)}
    if not changed <= ALLOWED_AMENDMENT_CHANGES:
        raise ValueError("Reproduction would change scientific amendment fields: " + repr(changed))
    write_json(path, replacement)
    digest = sha(path)
    path.with_suffix(".sha256").write_text(digest + "  " + path.name + "\n")
    return digest


def run_command(argv, root, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ)
    environment.update(PYTHONUNBUFFERED="1", OPENBLAS_NUM_THREADS="2",
                       OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", NUMEXPR_NUM_THREADS="2")
    # External runners explicitly use one numerical thread in each worker.
    print("RUN " + shlex.join(argv), flush=True)
    print("LOG " + str(log_path), flush=True)
    with log_path.open("x") as log:
        subprocess.run(argv, cwd=root, env=environment, stdout=log,
                       stderr=subprocess.STDOUT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True,
                        help="Fresh workspace already rebuilt by code/prepare_refit.py")
    parser.add_argument("--external-jobs", type=int, choices=(1, 2), default=2,
                        help="External worker processes; kernel jobs always run sequentially")
    parser.add_argument("--dry-run", action="store_true",
                        help="Validate the fresh workspace and print commands without writing or fitting")
    args = parser.parse_args()
    root = args.root.resolve()
    phases = command_plan(root, args.external_jobs)
    inherited_bytes, inherited = preflight(root, phases)
    if args.dry_run:
        print(json.dumps({"status": "PREFLIGHT_PASS_COMMANDS_ONLY", "root": str(root),
                          "independent_blind_evaluation": False, "phases": phases}, indent=2))
        return
    driver_sha = sha(__file__)
    inherited_sha = hashlib.sha256(inherited_bytes).hexdigest()
    original_copy = root / "provenance/optimization_amendment_01.original.json"
    original_copy.parent.mkdir(parents=True, exist_ok=True)
    with original_copy.open("xb") as handle:
        handle.write(inherited_bytes)
    original_copy.with_suffix(".sha256").write_text(inherited_sha + "  " + original_copy.name + "\n")
    record_path = root / "reproduction_run.json"
    record = {
        "status": "RUNNING_REPRODUCTION", "started_utc": now(), "root": str(root),
        "independent_blind_evaluation": False,
        "historical_models_or_completions_installed": False,
        "driver_sha256": driver_sha, "protocol_sha256": PROTOCOL_SHA256,
        "input_rebuild_audit_sha256": sha(root / "input_rebuild_audit.json"),
        "inherited_amendment_sha256": inherited_sha,
        "inherited_amendment_provenance": str(original_copy.relative_to(root)),
        "external_jobs": args.external_jobs, "phases": [],
    }
    write_json(record_path, record)
    amendment_sha = None
    sealed = False
    active_phase = None
    started = time.monotonic()
    try:
        for number, phase in enumerate(phases, 1):
            active_phase = phase["name"]
            if not sealed:
                assert_no_scoring_targets(root)
            phase_record = {"name": active_phase, "started_utc": now()}
            if phase["kind"] == "amendment":
                amendment_sha = write_reproduction_amendment(root, inherited_bytes, inherited)
                record["reproduction_amendment_sha256"] = amendment_sha
                phase_record["amendment_sha256"] = amendment_sha
            else:
                if AMENDMENT_HASH_TOKEN in phase["argv"] and amendment_sha is None:
                    raise RuntimeError("Reproduction amendment must be completed before continuation.")
                argv = [amendment_sha if value == AMENDMENT_HASH_TOKEN else value
                        for value in phase["argv"]]
                log = root / "logs/refit_all" / f"{number:02d}_{active_phase}.log"
                phase_record.update(argv=argv, log=str(log.relative_to(root)))
                run_command(argv, root, log)
                phase_record["log_sha256"] = sha(log)
                if active_phase == "seal_predictions":
                    if not (root / "predictions_frozen.json").is_file():
                        raise RuntimeError("Sealer returned without a prediction-freeze record.")
                    sealed = True
                    record["predictions_frozen_sha256"] = sha(root / "predictions_frozen.json")
            phase_record.update(status="PASS", finished_utc=now())
            record["phases"].append(phase_record)
            write_json(record_path, record)
        if sha(__file__) != driver_sha:
            raise RuntimeError("Full-refit driver changed during reproduction.")
        verify_hash(root / "protocol/experiment_protocol.json", PROTOCOL_SHA256)
        verify_hash(original_copy, inherited_sha)
        record.update(status="COMPLETE_REPRODUCTION", finished_utc=now(),
                      elapsed_seconds=time.monotonic() - started,
                      scoring_output="results/frozen_scores",
                      final_targets_accessed_only_after_prediction_seal=True)
        write_json(record_path, record)
        print(json.dumps({"status": record["status"], "root": str(root),
                          "independent_blind_evaluation": False,
                          "record": str(record_path),
                          "scores": str(root / "results/frozen_scores")}, indent=2))
    except Exception as exc:
        record.update(status="FAILED_REPRODUCTION", failed_phase=active_phase,
                      finished_utc=now(), elapsed_seconds=time.monotonic() - started,
                      error=type(exc).__name__ + ": " + str(exc))
        write_json(record_path, record)
        raise


if __name__ == "__main__":
    main()
