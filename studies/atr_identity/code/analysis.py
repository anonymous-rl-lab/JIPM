"""Score frozen ATR RNA identity fits using the S15 and S16 prediction units."""
import argparse
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.linalg import LinAlgError, lstsq, solve
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

KEY = ["input_rep", "partition", "fold", "pair_id"]
MATCH = ["row_id", "hgnc_a", "hgnc_b", "target_rep"]
ARMS = ["independent", "synchronous"]
COMPONENTS = ["total", "parent", "combination"]
PARTITIONS = [0, 1]
DIRECTIONS = [1, 2]
SEED = 20261130


def read_csv(path, **kwargs):
    return pd.read_csv(path, float_precision="round_trip", **kwargs)


def baseline_panel(path):
    d = read_csv(path, usecols=KEY + MATCH + ["pred_sync", "pred_independent", "observed"])
    d = d.sort_values(KEY).reset_index(drop=True)
    if len(d) != 63000 or d.duplicated(KEY).any() or not (d.target_rep + d.input_rep == 3).all():
        raise ValueError("Invalid baseline diagnostic keys.")
    sizes = d.groupby(["input_rep", "partition", "fold"]).size()
    if len(sizes) != 20 or not (sizes == 3150).all():
        raise ValueError("Evaluation records differ from the 20 archived ATR jobs.")
    ref = None
    for _, part in d.groupby(["input_rep", "partition"]):
        series = part.sort_values("pair_id")[["pair_id", "hgnc_a", "hgnc_b", "row_id"]].reset_index(drop=True)
        if not series.pair_id.is_unique or (ref is not None and not series.equals(ref)):
            raise ValueError("Pair graph or gene IDs differ across partitions.")
        ref = series
    assert len(ref) == 15750 and ref.hgnc_a.ne(ref.hgnc_b).all()
    target_diff = d.groupby(["input_rep", "pair_id"])["observed"].nunique().max()
    if target_diff != 1 or not np.isfinite(d.observed).all():
        raise ValueError("Scoring targets differ between the two partitions of an input direction.")
    return d, ref


def predictions(base, folder):
    frames = []
    for rep in DIRECTIONS:
        for part in PARTITIONS:
            for fold in range(5):
                path = folder / f"r{part}_f{fold}_D{rep}_Y{3-rep}" / "predictions.csv.gz"
                cols = ["repeat" if c == "partition" else c for c in KEY]
                frame = read_csv(path, usecols=cols + MATCH + ["pred_sync", "pred_independent"])
                frame = frame.rename(columns={"repeat": "partition"})
                if (len(frame) != 3150 or not (frame.input_rep == rep).all() or
                        not (frame.partition == part).all() or not (frame.fold == fold).all()):
                    raise ValueError(f"Split mismatch at {path}.")
                frames.append(frame)
    df = pd.concat(frames, ignore_index=True).sort_values(KEY).reset_index(drop=True)
    if not df[KEY + MATCH].equals(base[KEY + MATCH]):
        raise ValueError(f"Gene identifiers, row identity, split or replicate do not match at {folder}.")
    df["observed"] = base.observed
    return df


def errors(frame):
    values = []
    for direction in DIRECTIONS:
        splits = []
        for partition in PARTITIONS:
            g = frame[(frame.input_rep == direction) & (frame.partition == partition)].sort_values("pair_id")
            y = g.observed.to_numpy()
            splits.append(np.column_stack([y - g.pred_independent.to_numpy(), y - g.pred_sync.to_numpy()]))
        values.append(splits)
    a = np.stack(values)  # direction x partition x pair x arm
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite frozen prediction.")
    return a.transpose(2, 0, 1, 3)


def evaluate(raw, graph):
    # raw columns = mapping, direction, partition, arm. Compute each loss before averaging.
    n = len(graph)
    genes, index = np.unique(graph, return_inverse=True)
    index = index.reshape(n, 2)
    z = csr_matrix((np.ones(n * 2), (np.repeat(np.arange(n), 2), index.ravel())), shape=(n, len(genes)))
    matrix = raw.reshape(n, -1)
    gram = (z.T @ z).toarray()
    gram_projection = z @ solve(gram, z.T @ matrix, assume_a="pos")
    residual = matrix - gram_projection
    orth = np.max(np.abs(z.T @ residual))
    energy = np.stack([(matrix**2).mean(axis=0), (gram_projection**2).mean(axis=0),
                       (residual**2).mean(axis=0)], axis=-1)
    error = np.max(np.abs(energy[:, 0] - energy[:, 1:].sum(axis=-1)))
    if error > 1e-12 or orth > 1e-9:
        raise ValueError(f"Projection failed: {error=} {orth=}.")
    return energy.reshape(*raw.shape[1:], 3), index, float(error), float(orth)


def weighted(raw, index, draw_count, batch_size=32):
    # Same node draws, graph and weights in every mapping and both arms, with refitting
    # of the error projector on each weighted graph (the predictors remain fixed).
    matrix = raw.reshape(len(raw), -1)
    ngene = int(index.max()) + 1
    assert ngene == 178
    fst, snd = index.T
    ad = np.zeros((ngene, ngene))
    ad[fst, snd] = ad[snd, fst] = 1
    sums = np.zeros((matrix.shape[1], ngene, ngene))
    sums[:, fst, snd] = sums[:, snd, fst] = matrix.T
    squares = sums**2
    draws = np.random.default_rng(SEED).multinomial(ngene, np.full(ngene, 1/ngene), size=draw_count)
    records = []
    for start in range(0, len(draws), batch_size):
        node = draws[start:start + batch_size].astype(float).T
        degree = ad @ node
        weighted_sums = sums @ node
        mass = (degree * node).sum(axis=0) / 2
        sse = (node[None, :, :] * (squares @ node)).sum(axis=1) / 2
        for col in range(node.shape[1]):
            u = node[:, col]
            keep = (u > 0) & (degree[:, col] > 0)
            v = u[keep]
            gram = ad[np.ix_(keep, keep)] * v[:, None] * v[None, :]
            gram.flat[::len(v)+1] += v * degree[keep, col]
            rhs = v[:, None] * weighted_sums[:, keep, col].T
            try:
                beta = solve(gram, rhs, assume_a="pos", check_finite=False)
            except LinAlgError:
                beta = lstsq(gram, rhs, check_finite=False)[0]
            within = np.einsum("ij,ij->j", beta, rhs) / mass[col]
            total = sse[:, col] / mass[col]
            rem = total - within
            if rem.min() < -1e-12:
                raise ValueError("Weighted decomposition failed.")
            records.append(np.stack([total, within, rem], axis=-1))
    return np.stack(records).reshape(draw_count, *raw.shape[1:], 3).mean(axis=3)


def tabulate(energy, names, spec):
    rows = []
    for m, name in enumerate(names):
        for r, direction in enumerate(DIRECTIONS):
            for c, component in enumerate(COMPONENTS):
                for p, partition in enumerate(spec):
                    ind, sync = energy[m, r, p, :, c]
                    rows.append(dict(mapping=name, input_rep=direction, target_rep=3-direction,
                                     partition=partition, component=component, mse_independent=ind,
                                     mse_synchronous=sync, gain=ind-sync,
                                     relative_reduction_pct=100*(ind-sync)/ind))
    return pd.DataFrame(rows)


def contrasts(energy, names, ranges=None):
    gain = energy[:, :, 0] - energy[:, :, 1]  # mapping x direction x component
    rows = []
    if ranges is not None:
        bootstrap_gain = ranges[:, :, :, 0] - ranges[:, :, :, 1]
    if len(names) == 1:
        return pd.DataFrame()
    for k in range(1, len(names)+1):
        idx = np.array([k]) if k < len(names) else np.arange(1, len(names))
        name = names[k] if k < len(names) else "permutation_mean"
        pg = gain[idx].mean(axis=0)
        av = energy[idx].mean(axis=0)
        for r, d in enumerate(DIRECTIONS):
            for c, component in enumerate(COMPONENTS):
                real_gain = gain[0,r,c]
                if abs(real_gain) < 1.e-15:
                    raise ZeroDivisionError("Stable-code retention is undefined at near-zero real gain.")
                row = dict(mapping=name, n_maps=len(idx), input_rep=d, target_rep=3-d, component=component,
                           real_independent_mse=energy[0,r,0,c], real_synchronous_mse=energy[0,r,1,c],
                           permutation_independent_mse=av[r,0,c], permutation_synchronous_mse=av[r,1,c],
                           real_advantage_independent=av[r,0,c]-energy[0,r,0,c],
                           real_advantage_synchronous=av[r,1,c]-energy[0,r,1,c],
                           real_gain=real_gain, permutation_gain=pg[r,c], real_minus_permutation=real_gain-pg[r,c],
                           signed_retained_pct=100*pg[r,c]/real_gain,
                           permutation_gain_min=gain[idx,r,c].min(), permutation_gain_max=gain[idx,r,c].max())
                if ranges is not None:
                    a = bootstrap_gain[:,0,r,c]
                    b = bootstrap_gain[:,idx,r,c].mean(axis=1)
                    map_arms = ranges[:,:,r,:,c][:,idx,:].mean(axis=1)
                    real_arm_advantages = map_arms - ranges[:,0,r,:,c]
                    for label, v in (("real_gain",a),("permutation_gain",b),("real_minus_permutation",a-b),
                                     ("real_advantage_independent",real_arm_advantages[:,0]),
                                     ("real_advantage_synchronous",real_arm_advantages[:,1])):
                        row[f"{label}_node_q025"], row[f"{label}_node_q975"] = np.quantile(v,[.025,.975])
                rows.append(row)
    return pd.DataFrame(rows)


def check_prior(summary, reference):
    prior = read_csv(reference).query("panel == 'ATR'").set_index("input_rep")
    cols = {"mse_independent":"ind", "mse_synchronous":"sync", "gain":"gain"}
    discrepancy = 0.
    for row in summary.query("mapping == 'real'").itertuples():
        origin = prior.loc[row.input_rep]
        for field, suffix in cols.items():
            discrepancy = max(discrepancy, abs(getattr(row, field)-origin[f"{row.component}_{suffix}"]))
    if discrepancy > 1.e-12:
        raise ValueError(f"Inconsistent with published ATR loss decomposition ({discrepancy}).")
    return discrepancy


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--baseline", type=Path, help="v46 ATR scored all_oof.csv.gz")
    cli.add_argument("--real-fit", type=Path, help="Original 20 independently tuned real RNA job directories.")
    cli.add_argument("--map", action="append", default=[], metavar="NAME=DIR", help="One complete map's 20 original-format fits.")
    cli.add_argument("--compact-input", type=Path, help="Score the self-contained aligned error archive.")
    cli.add_argument("--save-compact", type=Path, help="Save the partition-specific archived errors after complete join verification.")
    cli.add_argument("--published", type=Path)
    cli.add_argument("--draws", type=int, default=2000)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    dirs = {"real": args.real_fit}
    for item in args.map:
        name, folder = item.split("=", 1)
        if name in dirs:
            raise ValueError(f"Duplicate map {name!r}")
        dirs[name] = Path(folder)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.compact_input is not None:
        if args.baseline or args.real_fit or args.map or args.save_compact:
            cli.error("Use --compact-input alone for the fixed-input replay.")
        with np.load(args.compact_input, allow_pickle=False) as comp:
            graph = comp["parent_ids"]
            names = comp["mapping_ids"].tolist()
            raw = comp["partition_record_errors"]
            diff = float(comp["original_prediction_max_difference"])
            baseline_sha = str(comp["baseline_sha256"])
        if (raw.shape != (15750,len(names),2,2,2) or graph.shape != (15750,2)
                or names[0] != "real" or len(np.unique(graph)) != 178 or not np.isfinite(raw).all()):
            raise ValueError("Invalid compact input.")
    else:
        if not args.baseline or not args.real_fit:
            cli.error("Provide both --baseline and --real-fit when reading native files.")
        base, ids = baseline_panel(args.baseline)
        arrs = []
        for name, folder in dirs.items():
            df = predictions(base, folder)
            if name == "real":
                diff = np.max(np.abs(df[["pred_independent","pred_sync"]].to_numpy()
                                     -base[["pred_independent","pred_sync"]].to_numpy()))
                if diff > 1.e-10:
                    raise ValueError(f"Original independently tuned predictions disagree with primary frozen scores ({diff=}).")
            arrs.append(errors(df))
        raw = np.stack(arrs, axis=1)
        names = list(dirs)
        graph = ids[["hgnc_a","hgnc_b"]].to_numpy(dtype=str)
        baseline_sha = hashlib.sha256(args.baseline.read_bytes()).hexdigest()
        if args.save_compact:
            np.savez_compressed(args.save_compact, parent_ids=graph, mapping_ids=np.asarray(names),
                                partition_record_errors=raw, original_prediction_max_difference=np.array(diff),
                                baseline_sha256=np.array(baseline_sha))
    with threadpool_limits(limits=1):
        energy, index, err, orth = evaluate(raw, graph)
        partition = tabulate(energy, names, PARTITIONS)
        mean_energy = energy.mean(axis=2)
        main_table = tabulate(mean_energy[:,:,None,:,:], names, ["mean"]).drop(columns="partition")
        ranges = weighted(raw, index, args.draws) if args.draws else None
    if ranges is not None:
        for i, row in main_table.iterrows():
            m, r = names.index(row.mapping), DIRECTIONS.index(row.input_rep)
            c = COMPONENTS.index(row.component)
            arms = ranges[:,m,r,:,c]
            paired = arms[:,0]-arms[:,1]
            main_table.loc[i,["gain_node_q025","gain_node_q975"]] = np.quantile(paired,[.025,.975])
            main_table.loc[i,["relative_reduction_pct_node_q025","relative_reduction_pct_node_q975"]] = np.quantile(100*paired/arms[:,0],[.025,.975])
    max_difference = check_prior(main_table,args.published) if args.published is not None else None
    compare = contrasts(mean_energy,names,ranges)
    partition.to_csv(args.out/"partition_mse.tsv",sep="\t",index=False,float_format="%.16g")
    main_table.to_csv(args.out/"mapping_mse.tsv",sep="\t",index=False,float_format="%.16g")
    if not compare.empty:
        compare.to_csv(args.out/"effect_contrasts.tsv",sep="\t",index=False,float_format="%.16g")
    receipt = dict(mappings=names, rows_per_mapping=4*len(graph), pairs=len(graph), genes=178,
                   per_mapping_jobs=20, partitions_per_pair_and_direction=2, gene_reweight_draws=args.draws,
                   node_resampling_seed=SEED, max_raw_orthogonality_error=orth,
                   max_projection_energy_difference=err, original_prediction_max_difference=diff,
                   published_mse_max_difference=max_difference,
                   evaluation_baseline_sha256=baseline_sha)
    (args.out/"scoring_receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps(receipt,indent=2))


if __name__ == "__main__":
    main()
