"""Sensitivity to reducing the fixed observed gene panel for a K=1 partner decision.

Usage: python robustness.py pairs.csv.gz output_dir
The true hit definition is the lowest ceil(m / 10) observed sensitizations among
the m retained partners and an observed sensitization below zero. All models,
rank scores and measured outcomes are held fixed; this is not a study bootstrap.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


METHODS = ['sr_rho_rankscore', 'kpmf_rho_rankscore']
SEED = 284018
REPETITIONS = 1000


def prepare_task(rows, gene_index):
    required = ['gene_a', 'gene_b', *METHODS, 'observed_rho']
    if rows[required].isna().any().any():
        raise ValueError('The locked analysis requires finite inputs on every retained pair.')
    p = rows[required].copy()
    p['id_a'] = rows.get('hgnc_a', p.gene_a)
    p['id_b'] = rows.get('hgnc_b', p.gene_b)
    p['pair_key'] = rows['pair_id'].astype(str) if 'pair_id' in rows else [
        '|'.join(sorted(pair)) for pair in zip(p.gene_a, p.gene_b)
    ]
    if not p.pair_key.is_unique or p.gene_a.eq(p.gene_b).any():
        raise ValueError('Unexpected duplicate pair or self edge within a task.')
    reverse = p.rename(columns={'gene_a': 'gene_b', 'gene_b': 'gene_a','id_a':'id_b','id_b':'id_a'})
    directed = pd.concat([p, reverse], ignore_index=True)
    anchors, lists = [], []
    for anchor, group in directed.groupby('gene_a', sort=True):
        if len(group) < 10:
            continue
        actual = group.sort_values(['observed_rho', 'id_b']).reset_index(drop=True)
        order = [actual.sort_values([c, 'id_b']).index.to_numpy() for c in METHODS]
        anchors.append(gene_index[anchor])
        lists.append((actual.gene_b.map(gene_index).to_numpy(), actual.observed_rho.to_numpy(), order))
    if not lists:
        raise ValueError('No eligible anchors.')
    width = max(len(item[0]) for item in lists)
    # One dummy gene, always absent, pads the neighborhood of each anchor.
    neighbors = np.full((len(lists), width), len(gene_index), dtype=np.int32)
    negative = np.zeros(neighbors.shape, dtype=bool)
    predicted_orders = [np.tile(np.arange(width, dtype=np.int32), (len(lists), 1)) for _ in METHODS]
    for i, (genes, y, orders) in enumerate(lists):
        neighbors[i, :len(y)] = genes
        negative[i, :len(y)] = y < 0
        for k, order in enumerate(orders):
            predicted_orders[k][i, :len(y)] = order
    return np.array(anchors), neighbors, negative, predicted_orders


def score_masks(task, masks):
    anchors, neighbors, negative, predicted_orders = task
    batches = []
    for start in range(0, len(masks), 32):
        keep = masks[start:start + 32]
        retained = keep[:, neighbors]
        counts = retained.sum(axis=2)
        eligible = (counts >= 10) & keep[:, anchors]
        rank = np.cumsum(retained, axis=2, dtype=np.int16)
        hit = retained & negative & (rank <= ((counts + 9) // 10)[:, :, None])
        scores = []
        for order in predicted_orders:
            sorted_keep = np.take_along_axis(retained, order[None, :, :], axis=2)
            first = sorted_keep.argmax(axis=2)
            choice = np.take_along_axis(order, first.T, axis=1).T
            success = np.take_along_axis(hit, choice[:, :, None], axis=2)[:, :, 0] & eligible
            scores.append(success.sum(axis=1))
        batches.append(np.column_stack([eligible.sum(axis=1), *scores]))
    return np.concatenate(batches)


def summarize(scenario, unit, differences):
    diff = np.asarray(differences, float)
    if not np.all(np.isfinite(diff)):
        raise ValueError(f'Undefined paired difference for {unit}.')
    return dict(scenario=scenario, unit=unit, draws=len(diff),
                sr_win_fraction=np.mean(diff > 1.e-12),
                tie_fraction=np.mean(np.abs(diff) <= 1.e-12),
                kpmf_win_fraction=np.mean(diff < -1.e-12),
                delta_hit_rate_mean_pp=100*diff.mean(),
                delta_hit_rate_p025_pp=100*np.quantile(diff, .025),
                delta_hit_rate_p975_pp=100*np.quantile(diff, .975))


def run(source, output):
    pairs = pd.read_csv(source)
    groups = pairs.groupby(['batch', 'direction'], sort=True)
    genes = sorted(set(pairs.gene_a) | set(pairs.gene_b))
    gene_index = {g: i for i, g in enumerate(genes)}
    tasks = {k: prepare_task(frame, gene_index) for k, frame in groups}
    if len(tasks) != 4 or len({x[0] for x in tasks}) != 2:
        raise ValueError('Four batch-by-replicate tasks required.')
    n = len(genes)
    retained = int(np.floor(.8 * n))
    mask = np.zeros((REPETITIONS, n + 1), dtype=bool)
    generator = np.random.default_rng(SEED)
    for i in range(REPETITIONS):
        mask[i, generator.choice(n, retained, replace=False)] = True
    full = np.ones((1, n + 1), dtype=bool)
    full[:, -1] = False
    no_hubs = full.copy()
    for gene in ['BARD1', 'BRCA2']:
        no_hubs[:, gene_index[gene]] = False
    output.mkdir(parents=True, exist_ok=True)
    summaries, joint, long = [], [], []
    for scenario, mask_group in [('thinned80', mask), ('full', full), ('full_removed_BARD1_BRCA2', no_hubs)]:
        differences = {}
        for (batch, direction), task in tasks.items():
            scores = score_masks(task, mask_group)
            diff = (scores[:, 1] - scores[:, 2]) / scores[:, 0]
            differences[(batch, direction)] = diff
            summaries.append(summarize(scenario, f'{batch}_{direction}', diff))
            long.append(pd.DataFrame(dict(scenario=scenario, draw=np.arange(len(scores)), batch=batch,
                direction=direction, scored_anchors=scores[:,0], sr_hits=scores[:,1], kpmf_hits=scores[:,2],
                delta_hit_rate=diff, kept_gene_count=mask_group.sum(axis=1))))
        by_batch = []
        for batch in sorted({k[0] for k in differences}):
            avg = np.mean([v for k,v in differences.items() if k[0] == batch], axis=0)
            by_batch.append(avg)
            summaries.append(summarize(scenario, f'{batch}_mean', avg))
        summaries.append(summarize(scenario, 'equal_batch_and_direction_mean', np.mean(by_batch,axis=0)))
        for level, values in [('both_batches',by_batch),('four_tasks',list(differences.values()))]:
            ds = np.stack(values)
            joint.append(dict(scenario=scenario, unit=level, draws=ds.shape[1],
                all_strict_sr_win=np.all(ds>1.e-12,axis=0).mean(),
                all_sr_noninferior=np.all(ds>=-1.e-12,axis=0).mean(),
                at_least_one_strict_sr_win=np.any(ds>1.e-12,axis=0).mean(),
                all_strict_kpmf_win=np.all(ds< -1.e-12,axis=0).mean()))
    pd.DataFrame(summaries).to_csv(output/'panel_stability_summary.csv', index=False)
    pd.DataFrame(joint).to_csv(output/'panel_stability_joint.csv', index=False)
    pd.concat(long, ignore_index=True).to_csv(output/'panel_stability_draws.csv.gz', index=False)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    opts=parser.parse_args()
    run(opts.source,opts.output)
