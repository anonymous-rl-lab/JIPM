"""Reproduce PARPi model scores and partner nominations from the released base data."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tempfile
import zipfile


HERE = Path(__file__).resolve().parent


def fingerprint(path):
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stage(script, args, env, log):
    with log.open("wb") as stream:
        done = subprocess.run([sys.executable, "-B", str(script), *map(str, args)],
                              env=env, stdout=stream, stderr=subprocess.STDOUT)
    if done.returncode:
        raise RuntimeError(f"{script.name} failed: {log.read_text(errors='replace')[-3000:]}")


def decision_counts(partner):
    import csv
    from collections import defaultdict

    data = defaultdict(dict)
    with gzip.open(partner / "scored_ledger.csv.gz", "rt", newline="") as fh:
        for row in csv.DictReader(fh):
            if row["scope"] == "within_full" and row["readout"] == "opposite_replicate":
                key = (row["batch"], row["direction"], row["anchor_id"])
                data[key][row["method"]] = row
    if len(data) != 1174 or not all(set(x) == {"unified", "legacy", "kpmf"} for x in data.values()):
        raise ValueError("Incomplete primary nomination ledger.")
    counts = {}
    for candidate, comparison in [("unified","legacy"), ("unified","kpmf"), ("legacy","kpmf")]:
        gain = loss = hits = changed = 0
        for records in data.values():
            new, ref = records[candidate], records[comparison]
            positive, ref_positive = new["hit"] == "True", ref["hit"] == "True"
            gain += int(positive and not ref_positive)
            loss += int(ref_positive and not positive)
            hits += int(positive)
            changed += int(new["partner_id"] != ref["partner_id"])
        counts[candidate + "_vs_" + comparison] = dict(hits=hits, changed=changed, repairs=gain, losses=loss)
    changes = []
    for records in data.values():
        new, ref = records["unified"], records["legacy"]
        if new["partner_id"] != ref["partner_id"]:
            changes.append(dict(batch=int(new["batch"]), direction=new["direction"], anchor=new["anchor"],
                                gamma_1_partner=ref["partner"], fitted_gamma_partner=new["partner"],
                                gamma_1_rank=int(float(ref["actual_rank"])),
                                fitted_gamma_rank=int(float(new["actual_rank"]))))
    return counts, changes


def run(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        raise RuntimeError("Use a Python interpreter with assertions enabled.")
    if output == root or root in output.parents:
        raise ValueError("Use an output directory outside the original base.")
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Output must be an empty or new directory.")
    manifest = json.loads((HERE / "reference_digests.json").read_text())
    for name, expected in manifest["base_files"].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Data release file differs from reference: {name}")
    env = {**os.environ, "OPENBLAS_NUM_THREADS":"1", "OMP_NUM_THREADS":"1",
           "MKL_NUM_THREADS":"1", "NUMEXPR_NUM_THREADS":"1", "PYTHONDONTWRITEBYTECODE":"1"}
    result, partner, logs = (output/n for n in ("parpi", "partners", "logs"))
    for directory in (result, partner, logs):
        directory.mkdir()
    with tempfile.TemporaryDirectory(prefix="parpi-working-", dir=output) as scratch:
        work = Path(scratch)
        stage(HERE / "prepare.py", [root, work / "cache"], env, logs/"restore.log")
        cache = work / "cache/engine"
        study = root / "studies/within_gene_rho"
        stage(HERE/"fit.py", [root, cache, result/"predictions.csv.gz"], env, logs/"fit.log")
        score_args = ["--upstream", root, "--cache", cache, "--results", result]
        stage(HERE/"score.py", score_args, env, logs/"scoring.log")
        stage(HERE/"replay_all.py", score_args, env, logs/"original_models.log")
        stage(HERE/"partner_score.py", ["--source",study,"--predictions",result/"predictions.csv.gz",
                                         "--result",partner], env, logs/"nomination.log")
        shutil.rmtree(partner / "inputs")
        stage(study/"run_replay.py", ["--output-dir",work/"reference_partners"],
              env, logs/"v42_partner_replay.log")
        shutil.copyfile(work/"reference_partners/verification.json", partner/"v42_partner_verification.json")
    verified = {}
    for name, expected in manifest["outputs"].items():
        actual = fingerprint(output/name)
        if actual != expected:
            raise ValueError(f"Output differs from reference: {name}; got {actual}; expected {expected}")
        verified[name] = actual
    receipt = {"status":"PASS", "prediction_rows":122442, "replayed_original_mse_count":198,
               "primary_nominations":1174, "repairs_vs_original_PaD":1, "losses_vs_original_PaD":1,
               "archive_input_kind":"Released three-seed fitted predictions, training-pool assignments and labels",
               "newly_fitted_parameters":4, "hash_scheme":"SHA-256 of file bytes, gzip outputs after decompression",
               "verified_outputs":verified}
    counts, changes = decision_counts(partner)
    receipt.update(primary_decision_comparisons=counts, fitted_gamma_changes_vs_gamma_1=changes,
                   warm_legacy="gamma=1 equals v42 full PaD-SR on the original partner pool",
                   cold_prediction="refitted matched no-L output used with either warm variant")
    (output/"verification.json").write_text(json.dumps(receipt, indent=2)+"\n")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.base, args.output), indent=2))
