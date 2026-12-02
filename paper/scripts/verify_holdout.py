"""Verify the matched-coverage ATR tables and uncertainty from the released predictions."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
from scipy.linalg import qr
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT.parent / "studies/atr_parent_holdout"
TABLES = AUDIT / "results"
COMPONENTS = ("total", "parent", "combination")


def independent_losses():
    with np.load(AUDIT / "sealed/fits_and_targets.npz", allow_pickle=False) as data:
        graph = np.column_stack([data["hgnc_a"], data["hgnc_b"]])
        blocks = data["outer_block"]
        errors = data["target"][:, None, None, :, None] - data["predictions"]
        regimes, maps = data["regimes"].tolist(), data["mapping"].tolist()
        if data["arms"].tolist() != ["independent", "synchronous"]:
            raise ValueError("Incorrect symmetry indexing")
        if (len(np.unique(data["pair_id"])), len(np.unique(graph)), errors.shape) != (5191, 178, (5191, 2, 6, 2, 2)):
            raise ValueError("Unexpected ATR pair or axis count")
    pooled = {}
    for block in np.unique(blocks):
        take = blocks == block
        raw = errors[take].reshape(take.sum(), -1)
        genes, gene_idx = np.unique(graph[take], return_inverse=True)
        incidence = np.zeros((take.sum(), len(genes)))
        incidence[np.repeat(np.arange(take.sum()), 2), gene_idx.ravel()] = 1
        q, r = qr(incidence, mode="economic")
        if np.min(np.abs(np.diag(r))) < 1e-9:
            raise ValueError("Rank-deficient incidence design")
        parent = q @ (q.T @ raw)
        residual = raw - parent
        for component, values in zip(COMPONENTS, (raw, parent, residual)):
            pooled[int(block), component] = (values ** 2).mean(axis=0).reshape(errors.shape[1:])
    for comp in COMPONENTS:
        pooled[None, comp] = np.average(
            [pooled[int(b), comp] for b in np.unique(blocks)],
            axis=0, weights=np.unique(blocks, return_counts=True)[1])
    records = []
    for (block, component), mse in pooled.items():
        for ri, cov in enumerate(regimes):
            for mi, name in enumerate(maps + ["permutation_mean"]):
                for di in range(2):
                    pair = mse[ri, mi, di, :] if mi < len(maps) else mse[ri, 1:, di, :].mean(axis=0)
                    records.append((block, cov, name, di + 1, component, *pair))
    return pd.DataFrame(records, columns=["block", "coverage", "map", "input_rep", "component",
                                          "mse_independent", "mse_synchronous"])


def check_cells(got, name, keys):
    cols = ["mse_independent", "mse_synchronous"]
    actual = got.set_index(keys)[cols].sort_index()
    expected = pd.read_csv(TABLES / name, sep="\t").set_index(keys)[cols].sort_index()
    pd.testing.assert_index_equal(actual.index, expected.index, exact=False)
    diff = np.abs(actual.to_numpy() - expected.to_numpy())
    np.testing.assert_allclose(diff, 0.0, rtol=0, atol=2e-13)
    return {"scalars": int(diff.size), "max_abs_error": float(diff.max())}


def check_effects(pooled):
    ref = pd.read_csv(TABLES / "paired_effects.tsv", sep="\t")
    df = pooled.set_index(["coverage", "map", "input_rep", "component"])
    rows = []
    for rec in ref.itertuples():
        values = []
        for cov in ("seen", "unseen"):
            real = df.loc[(cov,"real",rec.input_rep,rec.component)]
            perm = df.loc[(cov,"permutation_mean",rec.input_rep,rec.component)]
            gain_real = real.mse_independent - real.mse_synchronous
            gain_perm = perm.mse_independent - perm.mse_synchronous
            values.append({"rna_gain_synchronous": perm.mse_synchronous - real.mse_synchronous,
                           "rna_gain_independent": perm.mse_independent - real.mse_independent,
                           "correspondence_gain_real": gain_real,
                           "correspondence_gain_permutation_mean": gain_perm,
                           "real_minus_permuted_correspondence_gain": gain_real - gain_perm}[rec.contrast])
        expected = {"seen":values[0], "unseen":values[1], "unseen_minus_seen":values[1]-values[0]}[rec.coverage]
        rows.append(abs(float(expected)-rec.estimate))
    if len(rows) != 90 or max(rows) > 2e-13:
        raise ValueError("Holdout contrast mismatch")
    return {"scalars":len(rows), "max_abs_error":max(rows)}


def run(output):
    with threadpool_limits(limits=1):
        cells = independent_losses()
    keys = ["coverage", "map", "input_rep", "component"]
    pooled = cells[cells.block.isna()]
    summary = {"pooled_mse_qr": check_cells(pooled, "mapping_mse.tsv", keys),
               "block_mse_qr": check_cells(cells[cells.block.notna()].assign(
                   block=lambda x:x.block.astype(int)), "block_mse.tsv", ["block"]+keys),
               "effect_points_qr": check_effects(pooled)}
    with tempfile.TemporaryDirectory(prefix="jipm-holdout-") as temp:
        directory = Path(temp)
        run = subprocess.run([sys.executable, str(AUDIT/"scoring/score.py"), "replay", "--archive",
                              str(AUDIT/"sealed/fits_and_targets.npz"), "--out", str(directory), "--draws", "2000"],
                             check=True, capture_output=True, text=True)
        receipt = json.loads(run.stdout)
        if receipt["node_draws"] != 2000 or receipt["n_pairs"] != 5191:
            raise ValueError("Incorrect sampling unit or draw count")
        key = ["coverage","input_rep","target_rep","component","contrast"]
        saved = pd.read_csv(TABLES/"paired_effects.tsv", sep="\t").set_index(key).sort_index()
        rebuilt = pd.read_csv(directory/"paired_effects.tsv", sep="\t").set_index(key).sort_index()
        pd.testing.assert_frame_equal(saved, rebuilt, check_exact=False, atol=2e-12, rtol=1e-11)
        ranges = ["node_q025","node_q975"]
        summary["node_reweighting_replay"] = {
            "rows": len(saved), "range_endpoints": int(saved[ranges].size), "node_draws": receipt["node_draws"],
            "seed":receipt["node_seed"], "max_abs_range_difference":float(np.abs(saved[ranges]-rebuilt[ranges]).max().max())}
    summary["training_performed"] = False
    summary["inputs_sha256"]={str(p.relative_to(ROOT.parent)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (AUDIT/"sealed/fits_and_targets.npz",AUDIT/"scoring/score.py",TABLES/"mapping_mse.tsv",
                  TABLES/"block_mse.tsv",TABLES/"paired_effects.tsv")}
    encoded = json.dumps(summary, indent=2)+"\n"
    if output:
        output.write_text(encoded)
    print(encoded)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    run(parser.parse_args().out)
