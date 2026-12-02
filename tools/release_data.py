"""Verify the distribution and restore byte-identical shared data paths."""
import hashlib
import importlib.util
import subprocess
import sys
import json
import lzma
import os
from pathlib import Path
import shutil
import tempfile


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(root):
    manifest = json.loads((root / "MANIFEST.json").read_text())
    for name, expected in manifest["sha256"].items():
        path = root / name
        if not path.is_file() or sha(path) != expected:
            raise ValueError(f"Missing or modified release file: {name}")
    restored = json.loads((root / "data/reconstructed_files.json").read_text())
    present = 0
    for name, expected in restored.items():
        path = root / name
        if path.exists():
            if not path.is_file() or sha(path) != expected:
                raise ValueError(f"Modified reconstructed input: {name}")
            present += 1
    print(f"Verified {len(manifest['sha256'])} distribution files and {present} restored inputs (SHA-256).")


def _install(root, row):
    path = root / row["path"]
    if path.exists():
        if path.is_file() and sha(path) == row["sha256"]:
            return False
        raise ValueError(f"Restored path contains different data: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    source = root / row["source"]
    if row["kind"] == "copy" and sha(source) != row["sha256"]:
        raise ValueError(f"Source checksum mismatch: {source}")
    # An atomic install also permits two study runs to start concurrently.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        if row["kind"] == "copy":
            shutil.copyfile(source, tmp)
        elif row["kind"] == "xz":
            with lzma.open(source, "rb") as src, tmp.open("wb") as dst:
                shutil.copyfileobj(src, dst)
        else:
            raise ValueError(f"Unknown input encoding: {row['kind']}")
        if sha(tmp) != row["sha256"]:
            raise ValueError(f"Restored data checksum mismatch: {path}")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return True


def prepare(root):
    index = root / "data" / "reconstructed_files.json"
    expected = json.loads(index.read_text())
    missing = []
    for name, expected_hash in expected.items():
        path = root / name
        if not path.exists():
            missing.append(name)
        elif sha(path) != expected_hash:
            raise ValueError(f"Existing restored input has different bytes: {name}")
    if not missing:
        return
    # Restore source aliases before downstream readers open any of these files.
    aliases = json.loads((root / "data/restore.json").read_text())
    for row in aliases:
        _install(root, row)
    env = os.environ.copy()
    env.update(dict.fromkeys(("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                              "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"), "1"))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    modules = root / "studies/correspondence"
    subprocess.run([sys.executable, "-B", str(modules / "materialize.py"), "all"],
                   env=env, cwd=root, check=True)
    subprocess.run([sys.executable, "-B", str(root / "tools/restore_shared_measurements.py")],
                   env=env, cwd=root, check=True)
    diagnostic = root / "Diagnostics/sealed_inputs.npz"
    if not diagnostic.exists():
        spec = importlib.util.spec_from_file_location("jipm_diagnostics", diagnostic.with_name("reproduce.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        with tempfile.NamedTemporaryFile(dir=diagnostic.parent, delete=False) as fh:
            temp = Path(fh.name)
        try:
            mod.rebuild_shared_inputs(modules, temp)
            os.replace(temp, diagnostic)
        finally:
            temp.unlink(missing_ok=True)
    for name, expected_hash in expected.items():
        path = root / name
        if not path.is_file() or sha(path) != expected_hash:
            raise ValueError(f"Failed to reproduce original input bytes: {name}")
    print(f"All {len(expected)} compact input paths match their SHA-256 references.", flush=True)
