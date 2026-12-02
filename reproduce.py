#!/usr/bin/env python3
"""Run the JIPM v52 reproduction studies. Use 'list' to see the operations."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from tools.release_data import prepare, verify

ROOT = Path(__file__).resolve().parent

# Values are executable, study modes, default mode, and output flag.
STUDIES = {
    "paper": ("paper/reproduce.py", "check figures all", "all", "--out"),
    "base": ("base/reproduce.py", "all five e1 e2 e3 e4 e5 trio fong atr parpi partner", "", "--output"),
    "atr-correspondence": ("studies/correspondence/atr/reproduce.py", "score prepare refit", "score", "--work"),
    "parpi-correspondence": ("studies/correspondence/parpi/reproduce.py", "preflight replay reseal refit audit", "replay", "--work"),
    "atr-identity": ("studies/atr_identity/reproduce.py", "replay sample refit", "replay", "--work"),
    "atr-coverage": ("studies/atr_parent_holdout/reproduce.py", "replay splits refit figure", "replay", "--work"),
    "nominations": ("studies/parpi_supplement/reproduce.py", "summary scores all", "scores", "--work"),
    "concordance": ("studies/atr_concordance/reproduce.py", "", "", "--out"),
    "diagnostics": ("Diagnostics/reproduce.py", "", "", "--out"),
    "insights": ("studies/insights/reproduce.py", "", "", "--work"),
    "overlap": ("studies/correspondence/check_overlap.py", "", "", ""),
    "alignment": ("tools/check_scientific_alignment.py", "", "", "--out"),
    "records": ("tools/verify_supplement_records.py", "check simulate", "check", "--out"),
}

# These command names appear in the published Supplement. Keep older short
# spellings available to users of the v16 repository.
ALIASES = {
    "atr-coverage": ["atr-parent-holdout"],
    "nominations": ["parpi-supplement"],
    "concordance": ["atr-concordance"],
}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="list studies and operations")
    sub.add_parser("verify", help="check SHA-256 of the distributed repository")
    sub.add_parser("prepare", help="restore compact study inputs losslessly")
    for name, (_, modes, default, _) in STUDIES.items():
        cmd = sub.add_parser(name, aliases=ALIASES.get(name, []))
        cmd.set_defaults(study_name=name)
        if modes:
            if default:
                cmd.add_argument("mode", choices=modes.split(), nargs="?", default=default)
            else:
                cmd.add_argument("mode", choices=modes.split())
        cmd.add_argument("--out", "--work", type=Path, required=True,
                         help="new or empty directory outside the source tree")
        if name == "base":
            cmd.add_argument("--threads", type=int, choices=range(1, 9), default=1,
                             help="concurrent ATR jobs in base atr, trio or all")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use normal Python so that the study validation assertions are active.")
    if args.command == "list":
        for name, (path, modes, _, _) in STUDIES.items():
            names = ", ".join([name, *ALIASES.get(name, [])])
            print(f"{names:34s} {modes or '(run)':55s} {path}")
        return
    if args.command == "verify":
        verify(ROOT)
        return
    if args.command == "prepare":
        prepare(ROOT)
        return
    name = args.study_name
    output = args.out.resolve()
    if output.is_relative_to(ROOT) or (output.exists() and (not output.is_dir() or any(output.iterdir()))):
        parser.error("--out must be a new or empty directory outside this repository")
    if name != "records":
        prepare(ROOT)
    output.parent.mkdir(parents=True, exist_ok=True)
    path, modes, _, flag = STUDIES[name]
    cmd = [sys.executable, str(ROOT / path)]
    if name == "base":
        cmd += ["--study", args.mode, "--threads", str(args.threads)]
    elif modes:
        cmd += [args.mode]
    if name == "concordance":
        cmd += ["--base-root", str(ROOT), "--pair-ledger"]
    if name == "overlap":
        output.mkdir(exist_ok=True)
        study = ROOT / "studies/correspondence"
        cmd += [str(study / "atr/engine/fits"), str(study / "parpi/observed/results/pair_ledger.csv.gz"),
                str(output / "pairs_absent_from_ATR.csv")]
    elif name == "alignment":
        output.mkdir(exist_ok=True)
        cmd += [flag, str(output / "verification.json")]
    else:
        cmd += [flag, str(output)]
    env = os.environ.copy()
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)

if __name__ == "__main__":
    main()
