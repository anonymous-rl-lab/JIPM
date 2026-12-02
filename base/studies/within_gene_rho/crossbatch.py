"""Rank fixed single partners using one batch, then score using the other batch.

Usage: python crossbatch.py pairs.csv.gz results_directory
Input has one row per held-out pair and replicate direction in each batch.
Each direction's preexisting prediction uses only its source-replicate control.
The two raw score contrasts are averaged before ranking. Opposite-batch official
sensitization measurements are averaged across replicates for the reference.
"""
import argparse
from pathlib import Path
from math import ceil

import numpy as np
import pandas as pd

SCORES = {'sr': 'sr_rho_rankscore', 'kpmf': 'kpmf_rho_rankscore'}
KEY = ['pair_id', 'hgnc_a', 'hgnc_b', 'gene_a', 'gene_b']


def batch_tables(data):
    if data.duplicated(['batch', 'direction', 'pair_id']).any():
        raise ValueError("Duplicate batch-direction-pair rows.")
    if data[KEY + ['batch', 'direction']].isna().any().any():
        raise ValueError("Empty batch, direction, or gene identity.")
    tables = {}
    for batch, block in data.groupby('batch'):
        if block['direction'].nunique() != 2:
            raise ValueError(f"Found other than two replicate directions for {batch}.")
        for name in [*SCORES.values(), 'observed_rho']:
            if not np.isfinite(block[name]).all():
                raise ValueError(f"Missing or invalid {name} for {batch}.")
        by_pair = block.groupby(KEY, as_index=False, sort=False)
        if not by_pair.size()['size'].eq(2).all():
            raise ValueError(f"Some pairs do not have both directions in {batch}.")
        tables[batch] = by_pair[[*SCORES.values(), 'observed_rho']].mean()
    if len(tables) != 2:
        raise ValueError("Expected exactly two batches.")
    return tables


def select_for_anchor(anchor, pool):
    observed = pool.sort_values(['observed_rho', 'partner_id'])
    row = {'anchor': pool['anchor'].iloc[0], 'anchor_id': anchor, 'pool_size': len(pool)}
    observed_rank = {p: i for i, p in enumerate(observed.partner_id, 1)}
    for model, score in SCORES.items():
        picked = pool.sort_values([score, 'partner_id']).iloc[0]
        rank = observed_rank[picked.partner_id]
        row[f'{model}_partner'] = picked.partner
        row[f'{model}_partner_id'] = picked.partner_id
        row[f'{model}_pair_id'] = picked.pair_id
        row[f'{model}_observed_rho'] = picked.observed_rho
        row[f'{model}_observed_rank'] = rank
        row[f'{model}_hit'] = (rank <= ceil(len(pool) / 10)) and (picked.observed_rho < 0)
        row[f'{model}_best'] = rank == 1 and picked.observed_rho < 0
    old, new = row['kpmf_hit'], row['sr_hit']
    row['repair_or_loss'] = 'repair' if new and not old else ('loss' if old and not new else 'unchanged')
    row['rho_gain'] = row['kpmf_observed_rho'] - row['sr_observed_rho']
    return row


def evaluate(source, target, names):
    subset = source[KEY + list(SCORES.values())].merge(target[KEY + ['observed_rho']], on=KEY,
                                                       validate='one_to_one')
    if len(subset) != len(set(source.pair_id) & set(target.pair_id)):
        raise ValueError("The same pair maps to different identifiers across batches.")
    cols_a = {'gene_a': 'anchor', 'hgnc_a': 'anchor_id', 'gene_b': 'partner', 'hgnc_b': 'partner_id'}
    cols_b = {'gene_b': 'anchor', 'hgnc_b': 'anchor_id', 'gene_a': 'partner', 'hgnc_a': 'partner_id'}
    long = pd.concat([subset.rename(columns=c) for c in (cols_a, cols_b)], ignore_index=True)
    if long.duplicated(['anchor_id', 'partner_id']).any():
        raise ValueError("Duplicate partner in a single anchor pool.")
    groups = long.groupby('anchor_id', sort=True)
    picks = pd.DataFrame([select_for_anchor(anchor, pool) for anchor, pool in groups if len(pool) >= 10])
    picks.insert(0, 'target_batch', names[1])
    picks.insert(0, 'source_batch', names[0])
    summary = dict(source_batch=names[0], target_batch=names[1], common_pairs=len(subset),
                   all_anchors=groups.ngroups, eligible_anchors=len(picks),
                   same_partner=int((picks.sr_partner_id == picks.kpmf_partner_id).sum()),
                   repairs=int((picks.repair_or_loss == 'repair').sum()),
                   losses=int((picks.repair_or_loss == 'loss').sum()),
                   mean_rho_gain=picks.rho_gain.mean())
    for model in SCORES:
        for metric in ('hit', 'best'):
            summary[f'{model}_{metric}_count'] = int(picks[f'{model}_{metric}'].sum())
        summary[f'{model}_mean_selected_rho'] = picks[f'{model}_observed_rho'].mean()
        summary[f'{model}_negative_count'] = int((picks[f'{model}_observed_rho'] < 0).sum())
    return summary, picks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pairs', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    raw = pd.read_csv(args.pairs, dtype={'hgnc_a': str, 'hgnc_b': str, 'pair_id': str})
    tables = batch_tables(raw)
    names = sorted(tables)
    summaries = []
    picks = []
    for src, target in [names, names[::-1]]:
        summary, result = evaluate(tables[src], tables[target], (src, target))
        summaries.append(summary)
        picks.append(result)
    args.output.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(summaries)
    table = pd.concat(picks, ignore_index=True)
    summary.to_csv(args.output/'crossbatch_summary.csv', index=False)
    table.to_csv(args.output/'crossbatch_anchors.csv', index=False)
    table.loc[table['repair_or_loss'] != 'unchanged'].to_csv(args.output/'crossbatch_changes.csv', index=False)
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
