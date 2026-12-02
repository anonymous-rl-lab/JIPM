"""Outcome-free ATR alignment probe and direct four-orientation spot-check.

Input CSV is the predictor-only table. No response or prediction table is read.
The original FeatureBank supplies precisely the archived fold-local input coordinate
system. Cross-checks calculate source RBFs directly from coordinates on 12 rows per
job; the full score vector comes from the report's primary kernel-generation step.
"""
import argparse
import gzip
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.spatial.distance import cdist, pdist
from threadpoolctl import threadpool_limits


SELF = Path(__file__).resolve()
PROBE = SELF.parent
JIPM = PROBE.parent
DEFAULT_ATR = JIPM.parent / 'release11/validation/run/atr/prepared'
DIRECTIONS = (1, 2)
AUDIT_TOL = 2e-8


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def csv_gz(frame, path):
    # No timestamp or machine path enters gzip header.
    with path.open('wb') as raw, gzip.GzipFile(filename='', fileobj=raw, mode='wb', mtime=0) as gz:
        gz.write(frame.to_csv(index=False, float_format='%.17g', lineterminator='\n').encode())


def read_fold(atr, partition, fold, rep):
    name = f'r{partition}_f{fold}'
    split_path = atr / 'protocol/splits' / (name + '.json')
    spec = json.loads(split_path.read_text())
    job = f'{name}_D{rep}_Y{3-rep}'
    cfg_path = atr / 'results' / job / 'selected_configs.json'
    cfg = json.loads(cfg_path.read_text())['joint']
    keys = ('family', 'pca', 'm', 'we', 'wd', 'alpha')
    retained = {k: cfg[k] for k in keys}
    expected = dict(family='joint', pca=64, m=1536, we=0.1, wd=1., alpha=0.01)
    if retained != expected:
        raise ValueError(f'Settings do not match locked ATR protocol for {job}: {retained}')
    return job, spec, retained, split_path, cfg_path


def indexing(spec):
    row_ids = np.asarray(spec['universe'], dtype=np.int64)
    if len(row_ids) != len(np.unique(row_ids)):
        raise ValueError('Duplicate row ID in universe')
    loc = pd.Index(row_ids)
    train = loc.get_indexer(spec['outer_train'])
    test = loc.get_indexer(spec['outer_test'])
    if (train < 0).any() or (test < 0).any() or not np.array_equal(
        np.sort(np.r_[train, test]), np.arange(len(row_ids))
    ):
        raise ValueError('Invalid or overlapping outer split')
    return row_ids, train, test


def paths_for_jobs(atr):
    for r in (0, 1):
        for fold in range(5):
            for rep in DIRECTIONS:
                yield r, fold, rep, read_fold(atr, r, fold, rep)


def load_predictor_frame(atr, all_features):
    cols = None if all_features else ['row_id', 'pair_id', 'gene_a', 'gene_b']
    source = pd.read_csv(atr / 'data/eligible_features.csv', usecols=cols)
    return source.set_index('row_id', drop=False, verify_integrity=True)


def coordinates_to_rbf(x, xs, refs, query, land, width):
    scale = max(float(np.median(pdist(np.r_[x[refs], xs[refs]], 'sqeuclidean'))), 1e-8)
    # Axes: query orientation, landmark orientation, query, landmark.
    values = []
    for query_order in (x, xs):
        row = []
        for ref_order in (x, xs):
            sqdist = cdist(query_order[query], ref_order[land], 'sqeuclidean') / scale
            # Reproduce the float32 distance and exponential from original code.
            row.append(np.exp(-float(width) * sqdist.astype(np.float32)).astype(np.float64))
        values.append(row)
    return np.array(values)


def independent_reference(atr, results):
    sys.path.insert(0, str(atr / 'code'))
    from atr_core import FeatureBank
    all_features = load_predictor_frame(atr, all_features=True)
    out = []
    for r, fold, rep, (job, spec, cfg, _, _) in paths_for_jobs(atr):
        row_ids, train, test = indexing(spec)
        rows = all_features.loc[row_ids].reset_index(drop=True)
        bank = FeatureBank(atr / 'data', rows, train, rep, spec['landmark_seed'], max_landmarks=cfg['m'])
        land = bank.land[:cfg['m']]
        tr_other = np.setdiff1d(train, land)
        # Include own landmarks, other training rows and held-out queries.
        groups = {'train_landmark': np.sort(land)[:4], 'train_other': tr_other[:4],
                  'heldout': np.sort(test)[:4]}
        query = np.concatenate(list(groups.values()))
        sample_types = np.repeat(list(groups), 4)
        e = coordinates_to_rbf(*bank.E(cfg['pca']), bank.ref, query, land, cfg['we'])
        d = coordinates_to_rbf(bank.d, bank.ds, bank.ref, query, land, cfg['wd'])
        # Independent orientation choices produce 16 terms. Each empirical average
        # includes both query and landmark choices, even if representation symmetry
        # would reduce the number of distinct terms to two.
        raw_sync = np.mean(e * d, axis=(0, 1))
        raw_ind = np.mean(e, axis=(0, 1)) * np.mean(d, axis=(0, 1))
        gap4 = raw_sync - raw_ind
        # Historical code uses canonical landmark orientation with 2 query orders.
        # Swap both members of the query in both sources vs swap just one source.
        alt = (e[0, 0] - e[1, 0]) * (d[0, 0] - d[1, 0]) / 4
        simultaneously_swapped = (e[1, 0] - e[0, 0]) * (d[1, 0] - d[0, 0]) / 4
        if np.max(np.abs(gap4 - alt)) > AUDIT_TOL:
            raise ValueError(f'Four-orientation reduction exceeds tolerance in {job}')
        if not np.array_equal(alt, simultaneously_swapped):
            raise ValueError(f'Unsigned exchange equivariance failed in {job}')
        for i, q in enumerate(query):
            kept = land != q
            score4 = np.sqrt(np.mean(gap4[i, kept] ** 2))
            out.append(dict(partition=r, fold=fold, input_rep=rep, row_id=int(row_ids[q]),
                            sample=sample_types[i], n_landmarks=int(kept.sum()),
                            score_four_orientation=float(score4),
                            max_entry_identity_diff=float(np.max(abs(gap4[i] - alt[i]))),
                            max_entry_swap_diff=float(np.max(abs(alt[i]-simultaneously_swapped[i])))))
    audit = pd.DataFrame(out)
    audit.to_csv(results / 'direct_coordinate_checks.csv', index=False, float_format='%.17g')
    return audit


def assemble(atr, inputs, results):
    metadata = load_predictor_frame(atr, all_features=False)
    audits = pd.read_csv(results / 'direct_coordinate_checks.csv', float_precision='round_trip')
    if len(audits) != 20 * 12:
        raise ValueError('Direct coordinate audit incomplete')
    calls, details, provenance = [], [], []
    for r, fold, rep, (job, spec, cfg, sfile, cfile) in paths_for_jobs(atr):
        row_ids, train, test = indexing(spec)
        inpath = inputs / (job + '.npz')
        with np.load(inpath, allow_pickle=False) as af:
            supplied_ids = af['row_id']
            if not np.array_equal(supplied_ids, row_ids):
                raise ValueError(f'Score IDs differ from original universe: {job}')
            score = af['score']
            landmark_ids = af['landmark_row_id']
        if score.shape != (len(row_ids),) or not np.isfinite(score).all() or (score < 0).any():
            raise ValueError(f'Invalid score vector in {job}')
        land = np.random.default_rng(spec['landmark_seed']).permutation(train)[:cfg['m']]
        if not np.array_equal(landmark_ids, row_ids[land]):
            raise ValueError(f'Landmarks differ from frozen selection: {job}')
        if metadata.loc[row_ids, 'pair_id'].duplicated().any():
            raise ValueError(f'Duplicate pair among probe rows for {job}')
        audit = audits.query('partition == @r and fold == @fold and input_rep == @rep')
        if len(audit) != 12:
            raise ValueError(f'Missing independent check in {job}')
        tested = pd.Index(row_ids).get_indexer(audit.row_id)
        maxdiff = float(np.max(np.abs(score[tested] - audit.score_four_orientation.to_numpy())))
        if (tested < 0).any() or maxdiff > AUDIT_TOL:
            raise ValueError(f'Full scorer failed direct recalculation: {job}: {maxdiff:.10g}')
        median = np.median(score[train])
        high = score > median
        base = metadata.loc[row_ids[test]].reset_index(drop=True).copy()
        base.insert(0, 'direction', f'D{rep}_Y{3-rep}')
        base.insert(0, 'input_rep', rep)
        base.insert(0, 'fold', fold)
        base.insert(0, 'partition', r)
        base['score'] = score[test]
        base['train_median'] = median
        base['group'] = np.where(high[test], 'high', 'low')
        calls.append(base)
        n_high = int(high[test].sum())
        n_low = len(test) - n_high
        details.append(dict(partition=r, fold=fold, input_rep=rep, direction=f'D{rep}_Y{3-rep}',
                            n_train=len(train), n_test=len(test), n_landmarks=len(land),
                            train_median=float(median), train_high=int(high[train].sum()),
                            train_low=int((~high[train]).sum()), train_median_ties=int((score[train]==median).sum()),
                            test_high=n_high, test_low=n_low, test_median_ties=int((score[test]==median).sum()),
                            test_high_fraction=n_high/len(test), test_low_fraction=n_low/len(test),
                            coverage_pass=min(n_low,n_high)/len(test)>=.10, direct_score_max_diff=maxdiff))
        provenance.append(dict(job=job, split_sha256=digest(sfile), archived_selected_configs_sha256=digest(cfile),
                               score_input_sha256=digest(inpath), retained_settings=cfg))
    oof = pd.concat(calls, ignore_index=True)
    if oof.duplicated(['partition','input_rep','pair_id']).any() or len(oof) != 63000:
        raise ValueError('OOF records incomplete or duplicated')
    csv_gz(oof, results / 'moderator_oof.csv.gz')
    summary = pd.DataFrame(details)
    summary.to_csv(results / 'moderator_fold_audit.csv', index=False, float_format='%.17g')
    membership = []
    for direction, group in oof.groupby('direction'):
        w = group.pivot(index='pair_id', columns='partition', values='group')
        if len(w) != 15750 or w.isna().any().any():
            raise ValueError('Cross-partition membership incomplete')
        for first in ('high','low'):
            for second in ('high','low'):
                membership.append(dict(direction=direction, group_partition0=first,group_partition1=second,
                                       n_pairs=int(((w[0]==first) & (w[1]==second)).sum())))
    pd.DataFrame(membership).to_csv(results / 'moderator_partition_agreement.csv', index=False)
    files = {n: digest(atr / n) for n in ['code/atr_core.py','data/eligible_features.csv',
                                          'data/gene_expression.npz','data/gene_quality.csv']}
    audit_receipt = dict(script_sha256=digest(SELF), protocol_sha256=digest(JIPM/'protocol/ATR_ALIGNMENT_PROTOCOL.md'),
                         files_held_outcome_blind=files, jobs=provenance, python=platform.python_version(),
                         numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,
                         direct_audit_rows=len(audits), direct_audit_tolerance=AUDIT_TOL,
                         four_orientation_max_diff=float(audits.max_entry_identity_diff.max()),
                         all_fold_coverage_pass=bool(summary.coverage_pass.all()))
    (results/'moderator_receipt.json').write_text(json.dumps(audit_receipt,indent=2,sort_keys=True)+'\n')
    print(summary[['test_high_fraction','test_low_fraction','direct_score_max_diff']].agg(['min','max']).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--atr', type=Path, default=DEFAULT_ATR)
    ap.add_argument('--inputs', type=Path, default=PROBE/'inputs')
    ap.add_argument('--results', type=Path, default=PROBE/'results')
    ap.add_argument('--mode', choices=['direct','assemble','both'],default='both')
    opts = ap.parse_args()
    opts.results.mkdir(parents=True, exist_ok=True)
    atr = opts.atr.resolve()
    with threadpool_limits(limits=1):
        if opts.mode in ('direct','both'):
            independent_reference(atr, opts.results)
        if opts.mode in ('assemble','both'):
            assemble(atr, opts.inputs, opts.results)


if __name__=='__main__':
    main()
