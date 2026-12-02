"""Frozen Costanzo raw growth-record to D feature adapter.

This is a measured-fitness adapter. It is not an RNA-to-fitness conversion.
All RBF measurement scales come from the archived 657 development pairs.
No new batch statistics, labels or model fitting are used at prediction time.
"""
from __future__ import annotations
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
import pandas as pd
try:
    from .costanzo_row_features_original import row_features
except ImportError:
    from costanzo_row_features_original import row_features

DEFAULT_CONSTANTS = Path(__file__).with_name('costanzo_d_fixed_constants.json')
REQUIRED = ('u', 'v', 'a', 'b', 'z', 'sd', 'p', 'epsilon')


def aggregate_raw_records(records, pair_order=None):
    """Aggregate real raw Costanzo measurements; a/b refer to u/v.

    Required values: u/v gene identities, a/b single fitness (NaN allowed),
    z double fitness, sd double SD, p reported p value, epsilon reported
    interaction score. If supplied, environment must be DMA30. No self pairs.

    pair_order optionally requests exact output orientations/order. Raw
    reverse orientations are aligned by swapping a/b. Every requested pair
    must have records. Unrequested records are counted, not silently used.
    Both input orientations count as separate measurements, as in the archive;
    the caller must not duplicate a measurement by adding a reversed copy.
    """
    table = pd.DataFrame(records).copy()
    missing = sorted(set(REQUIRED)-set(table.columns))
    if missing:
        raise ValueError(f'Missing raw-measurement fields: {missing}')
    if table.empty:
        raise ValueError('No measured double records supplied.')
    if 'environment' in table:
        env = table.environment.astype(str)
        if not env.eq('DMA30').all():
            raise ValueError('Frozen interface requires Costanzo DMA30 measurements.')
    if table[['u', 'v']].isna().any().any():
        raise ValueError('Gene identities cannot be missing.')
    table['u'] = table.u.astype(str)
    table['v'] = table.v.astype(str)
    if (table.u == table.v).any():
        raise ValueError('Self pairs are outside this adapter interface.')
    for k in REQUIRED[2:]:
        table[k] = pd.to_numeric(table[k], errors='raise').astype(float)
    for k in ['a', 'b']:
        if np.isinf(table[k]).any() or ((table[k] <= 0) & table[k].notna()).any():
            raise ValueError(f'{k} must be positive measured fitness or NaN.')
    if not np.isfinite(table[['z', 'sd', 'p', 'epsilon']].to_numpy()).all():
        raise ValueError('Double measurement, SD, p, and epsilon must be finite.')
    if (table.sd < 0).any() or ((table.p < 0) | (table.p > 1)).any():
        raise ValueError('SD must be nonnegative and p must lie in [0,1].')

    if pair_order is None:
        pair_order = sorted({tuple(sorted((u, v))) for u, v in zip(table.u, table.v)})
    else:
        pair_order = [(str(u), str(v)) for u, v in pair_order]
    canonical = [tuple(sorted(p)) for p in pair_order]
    if len(set(canonical)) != len(canonical):
        raise ValueError('Each unordered requested pair must appear exactly once.')
    wanted = dict(zip(canonical, pair_order))
    groups = defaultdict(list)
    skipped = 0
    for r in table.itertuples(index=False):
        key = tuple(sorted((r.u, r.v)))
        if key not in wanted:
            skipped += 1
            continue
        pair = wanted[key]
        a, b = (r.a, r.b) if (r.u, r.v) == pair else (r.b, r.a)
        groups[pair].append((a, b, r.z, r.sd, r.p, r.epsilon))
    absent = [p for p in pair_order if not groups[p]]
    if absent:
        raise ValueError(f'{len(absent)} requested pairs lack a real double measurement: {absent[:5]}')
    mats = [[], [], [], []]
    audit_rows = []
    for u, v in pair_order:
        rows = groups[(u, v)]
        blocks = [[], [], [], []]
        for a, b, z, sd, p, reported in rows:
            vals = row_features(a, b, z, sd, p, reported, len(rows))
            for k in range(4):
                blocks[k].append(vals[k])
        arrays = [np.array(x) for x in blocks]
        med = [np.median(x, axis=0) for x in arrays]
        scatter = np.median(abs(arrays[2]-med[2]), axis=0)
        agreement = abs(np.mean(np.sign(arrays[2]), axis=0))
        med[3] = np.r_[med[3], scatter[1], scatter[3], agreement[1], agreement[3]]
        for k in range(4):
            mats[k].append(med[k])
        arr = np.asarray(rows)
        audit_rows.append(dict(u=u, v=v, n_records=len(rows),
            missing_single_raw_records=int(np.isnan(arr[:, :2]).any(axis=1).sum()),
            both_singles_observed_in_all_records=bool(np.isfinite(arr[:, :2]).all()),
            n_observed_a=int(np.isfinite(arr[:, 0]).sum()),
            n_observed_b=int(np.isfinite(arr[:, 1]).sum())))
    mats = [np.asarray(x, dtype=float) for x in mats]
    if not all(np.isfinite(x).all() for x in mats):
        raise ValueError('Raw formulas produced nonfinite features; no imputation applied.')
    return dict(pairs=np.asarray(pair_order, dtype=str),
                odd=np.c_[mats[0], mats[2]], symmetric=np.c_[mats[1], mats[3]],
                pair_audit=pd.DataFrame(audit_rows),
                input_record_count=len(table), ignored_unrequested_records=skipped)


def encode_costanzo_d(records, pair_order=None, constants_path=DEFAULT_CONSTANTS):
    """Return odd(12), xd(33), xdr(33) using fixed historic constants."""
    constants = json.loads(Path(constants_path).read_text())
    if constants['schema'] != 'Costanzo_DMA30_original_12odd_21symmetric':
        raise ValueError('Unexpected constants schema.')
    raw = aggregate_raw_records(records, pair_order)
    so = np.asarray(constants['odd_rms'], dtype=float)
    ss = np.asarray(constants['symmetric_rms'], dtype=float)
    if so.shape != (12,) or ss.shape != (21,) or np.any(so <= 0) or np.any(ss <= 0):
        raise ValueError('Invalid frozen scales.')
    do = np.tanh(raw['odd']/so)
    de = np.tanh(raw['symmetric']/ss)
    return {**raw, 'xd':np.c_[do, de], 'xdr':np.c_[-do, de]}
