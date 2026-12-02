"""Replay paper v42 partner nomination and Figure 7 against frozen reference files."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent


def digest(path, inflate=False):
    opener = gzip.open if inflate else open
    with opener(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_digest(path, expected, inflate=False):
    actual = digest(path, inflate)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: {actual}, expected {expected}")
    return actual


def replay(work):
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest["source_files"].items():
        check_digest(ROOT / name, expected)
    if (ROOT / "protocol.sha256").read_text().split()[0] != digest(ROOT / "protocol.md"):
        raise ValueError("The protocol differs from its originally recorded checksum")
    # Only code and prediction-time/evaluation inputs are copied. The output directory
    # starts empty. Reference ledgers are opened only after recomputation.
    for name in manifest["replay_inputs"]:
        source = ROOT / name
        target = work / name
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(source, target)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", MPLCONFIGDIR=str(work / ".mpl"),
               MPLBACKEND="Agg", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", PYTHONHASHSEED="0", TZ="UTC")
    with (work / "replay.log").open("w", encoding="utf-8") as log:
        for command in (["reproduce.py"], ["draw_fig7.py", "--data", "output", "--output", "figures"]):
            proc = subprocess.run([sys.executable, "-B", *command], cwd=work, env=env,
                                  stdout=log, stderr=subprocess.STDOUT)
            if proc.returncode:
                log.flush()
                tail = (work / "replay.log").read_text(errors="replace").splitlines()[-25:]
                raise RuntimeError("\n".join(tail))
    outputs = work / "output"
    expected_names = set(manifest["reference_outputs"])
    if {p.name for p in outputs.iterdir()} != expected_names:
        raise ValueError("Generated output inventory differs from the published inventory")
    if {p.name for p in (ROOT / "output").iterdir()} != expected_names:
        raise ValueError("Reference output inventory differs from the manifest")
    records = {}
    for name in sorted(expected_names):
        inflate = name.endswith(".gz")
        sha = manifest["reference_outputs"][name]
        check_digest(ROOT / "output" / name, sha, inflate)
        records[name] = check_digest(outputs / name, sha, inflate)
    figures = {}
    for name, sha in manifest["paper_figure7"].items():
        figures[name] = check_digest(work / "figures" / name, sha)
    return {"status": "PASS", "reference_outputs": records, "figure7": figures,
            "comparison": "SHA-256 of exact bytes; gzip CSV compared after decompression."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        help="write verified tables, figures, report and log to a new directory")
    args = parser.parse_args()
    target = args.output_dir.resolve() if args.output_dir is not None else None
    if target:
        if target.exists():
            parser.error(f"output directory already exists: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="pad-partner-", dir=target.parent if target else None) as temp:
        work = Path(temp)
        report = replay(work)
        if target:
            export = work / "export"
            export.mkdir()
            for name in ("output", "figures", "replay.log"):
                (work / name).rename(export / name)
            (export / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
            export.rename(target)
        print(f"PASS: {len(report['reference_outputs'])} exact study outputs and "
              f"{len(report['figure7'])} exact published Figure 7 files.")
        if target:
            print(f"Verified results: {target}")


if __name__ == "__main__":
    main()
