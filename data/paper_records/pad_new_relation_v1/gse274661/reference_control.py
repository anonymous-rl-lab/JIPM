#!/usr/bin/env python3
"""Frozen-family Control RNA reference; never train or inspect predictions.

The `run` subcommand requires a prediction seal before any matrix access.
`selftest` uses only synthetic inputs. `audit-legacy` uses only old Dixit data.
No gene-specific GSE274661 result is read by import, help, selftest, or legacy audit.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import json
from pathlib import Path
import re
import tempfile
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent
SELF = Path(__file__).resolve()
SAMPLE = 'GSM8454314'
WT = ('YMN478bc_BYc1', 'YMN479bc_BYc2')
PAIR_COLUMNS = ('pair_id', 'target_a', 'target_b', 'systematic_a', 'systematic_b')


def utc() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha(path: Path) -> str:
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def save_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def event(path: Path, **value) -> None:
    with path.open('a') as handle:
        handle.write(json.dumps({'utc': utc(), **value}, allow_nan=False) + '\n')


def boundary(ratio, n1, means1, variances1, n0, means0, variances0, weights=None):
    """Welch/Satterthwaite test of weighted mu1 - ratio * mu0 at zero.

    A one-element vector is the present single-lane comparison. Multiple
    components are supported exclusively to verify parity with old Dixit.
    Inputs are means/variances of LINEAR CP10K values, not logged values.
    """
    n1, m1, v1, n0, m0, v0 = [np.atleast_1d(np.asarray(x, dtype=float))
                              for x in (n1, means1, variances1, n0, means0, variances0)]
    w = np.full(len(n1), 1.0 / len(n1)) if weights is None else np.asarray(weights, dtype=float)
    if not all(len(x) == len(w) for x in (n1, m1, v1, n0, m0, v0)):
        raise ValueError('Mismatched boundary components')
    if ratio <= 0 or np.any(n1 <= 1) or np.any(n0 <= 1) or np.any(v1 <= 0) or np.any(v0 <= 0):
        raise ValueError('Nonpositive variance, boundary, or insufficient sample size')
    if not np.isfinite(np.r_[n1, m1, v1, n0, m0, v0, w, ratio]).all():
        raise ValueError('Nonfinite boundary inputs')
    if np.any(w < 0) or not np.isclose(w.sum(), 1.0):
        raise ValueError('Boundary weights must be nonnegative and sum to one')
    contrast = float(np.dot(w, m1 - ratio * m0))
    terms = np.concatenate((w * w * v1 / n1, w * w * ratio * ratio * v0 / n0))
    variance = float(terms.sum())
    df = variance * variance / float(np.sum(terms * terms / (np.r_[n1, n0] - 1)))
    t_value = contrast / np.sqrt(variance)
    return dict(contrast=contrast, variance=variance, df=float(df), t=float(t_value),
                lower_tail=float(stats.t.cdf(t_value, df)), upper_tail=float(stats.t.sf(t_value, df)))


def holm(p_values: Iterable[float]) -> np.ndarray:
    """Holm adjusted p values; every planned claim remains in the vector."""
    p = np.asarray(list(p_values), dtype=float)
    if not np.isfinite(p).all() or np.any(p < 0) or np.any(p > 1):
        raise ValueError('Holm input must be finite probabilities')
    order = np.argsort(p, kind='stable')
    ordered = np.minimum(1.0, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    result = np.empty_like(ordered)
    result[order] = ordered
    return result


def moments(raw, library) -> dict:
    """A single predeclared readout/group; zeros are observations, -1 is missing."""
    raw = np.asarray(raw)
    library = np.asarray(library)
    out = dict(n=int(len(raw)), detected=int(np.sum(raw > 0)),
               finite_library=bool(np.all(library > 0)), observed=bool(np.all(raw >= 0)),
               mean=None, variance=None)
    if len(raw) and out['finite_library'] and out['observed']:
        x = 10000.0 * raw.astype(float) / library
        out['mean'] = float(np.mean(x))
        out['variance'] = float(np.var(x, ddof=1)) if len(x) > 1 else None
    return out


def direction_test(mutant: dict, control: dict, delta: float, rules: dict) -> dict:
    reasons = []
    for label, item, n_min, d_min in (
        ('mutant', mutant, rules['min_focal_cells'], rules['min_focal_detected_cells']),
        ('WT', control, rules['min_WT_cells'], rules['min_WT_detected_cells']),
    ):
        if item['n'] < n_min:
            reasons.append(label + '_low_cell_count')
        if item['detected'] < d_min:
            reasons.append(label + '_low_detected_count')
        if not item['finite_library']:
            reasons.append(label + '_nonpositive_library')
        if not item['observed']:
            reasons.append(label + '_missing_readout')
        if item['mean'] is None or not np.isfinite(item['mean']) or item['mean'] <= 0:
            reasons.append(label + '_nonpositive_or_missing_mean')
        if item['variance'] is None or not np.isfinite(item['variance']) or item['variance'] <= 0:
            reasons.append(label + '_degenerate_or_missing_variance')
    eligible = not reasons
    up = down = eq = effect = 1.0
    lower = upper = None
    if eligible:
        args = (mutant['n'], mutant['mean'], mutant['variance'],
                control['n'], control['mean'], control['variance'])
        lower = boundary(2.0 ** (-delta), *args)
        upper = boundary(2.0 ** delta, *args)
        down, up = lower['lower_tail'], upper['upper_tail']
        effect = min(1.0, 2.0 * min(up, down))
        eq = max(lower['upper_tail'], upper['lower_tail'])
    log_ratio = None
    if mutant['mean'] is not None and control['mean'] is not None and mutant['mean'] > 0 and control['mean'] > 0:
        log_ratio = float(np.log2(mutant['mean'] / control['mean']))
    result = dict(eligible=eligible, eligibility_reason=';'.join(reasons),
                  n_mutant=mutant['n'], n_WT=control['n'],
                  detected_mutant=mutant['detected'], detected_WT=control['detected'],
                  mean_mutant_cp10k=mutant['mean'], mean_WT_cp10k=control['mean'],
                  variance_mutant_cp10k=mutant['variance'], variance_WT_cp10k=control['variance'],
                  log2_ratio=log_ratio, p_up=up, p_down=down, p_effect=effect, p_equivalence=eq,
                  effect_sign=('up' if up < down else 'down' if down < up else 'undetermined'))
    for label, values in [('lower', lower), ('upper', upper)]:
        for key in ('contrast', 'variance', 'df', 't'):
            result[f'{label}_{key}'] = None if values is None else values[key]
    return result


def pair_category(e_ab, q_ab, e_ba, q_ba) -> tuple[str, int]:
    if (e_ab and q_ab) or (e_ba and q_ba):
        raise AssertionError('A direction cannot be substantial and equivalent simultaneously')
    if e_ab and q_ba:
        return 'A_to_B_scale_qualified', 1
    if e_ba and q_ab:
        return 'B_to_A_scale_qualified', -1
    if e_ab and e_ba:
        return 'bidirectional_effect', 0
    if q_ab and q_ba:
        return 'both_within_margin', 0
    if e_ab:
        return 'A_effect_reverse_unresolved', 0
    if e_ba:
        return 'B_effect_reverse_unresolved', 0
    return 'unresolved', 0


def decode_barcode(name: str) -> str:
    if name in WT:
        return '__WT__'
    if name.startswith('bc_'):
        return re.sub(r'_[123]$', '', name[3:])
    return '__UNASSIGNED__'


def read_features(path: Path):
    with gzip.open(path, 'rt') as handle:
        rows = [line.rstrip('\n').split('\t') for line in handle]
    ids = [row[0] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate feature IDs require pre-unblinding resolution')
    return rows


def selective_matrix_extract(path: Path, feature_ids, n_source_cells: int,
                             selected_columns, group_ids, readouts, allowed_groups, excluded_ids):
    """Read only nominated readout/group combinations; all endogenous genes enter denominators.

    An unplanned combination stays -1, never a fabricated measured zero.
    Other genes contribute only a per-cell scalar library sum. They are not
    retained, stratified by genotype, or used for additional outcomes.
    """
    selected_columns = np.asarray(selected_columns, dtype=int)
    lookup_cell = np.full(n_source_cells, -1, dtype=np.int64)
    lookup_cell[selected_columns] = np.arange(len(selected_columns))
    lookup_readout = {feature_ids.index(g): j for j, g in enumerate(readouts) if g in feature_ids}
    endogenous = np.asarray([not name.startswith('bc_') and name not in excluded_ids for name in feature_ids])
    raw = np.full((len(selected_columns), len(readouts)), -1, dtype=np.int32)
    for j, name in enumerate(readouts):
        if name in feature_ids:
            allowed = np.asarray([g == '__WT__' or g in allowed_groups[name] for g in group_ids])
            raw[allowed, j] = 0
    library = np.zeros(len(selected_columns), dtype=np.int64)
    seen = 0
    with gzip.open(path, 'rt') as handle:
        for line in handle:
            if not line.startswith('%'):
                nr, nc, nnz = map(int, line.split())
                break
        if nr != len(feature_ids) or nc != n_source_cells:
            raise ValueError('Matrix dimensions do not match frozen source metadata')
        for line in handle:
            i, col, value = map(int, line.split())
            i -= 1; col -= 1; seen += 1
            dest = lookup_cell[col]
            if dest < 0:
                continue
            if value < 0:
                raise ValueError('Negative UMI count')
            if endogenous[i]:
                library[dest] += value
            j = lookup_readout.get(i)
            if j is not None and raw[dest, j] >= 0:
                raw[dest, j] += value
    if seen != nnz:
        raise ValueError('Incomplete matrix stream')
    return raw, library, dict(n_features=nr, n_source_cells=nc, n_nonzero_entries=nnz,
                             n_selected_cells=len(selected_columns),
                             n_readouts=len(readouts), n_endogenous_features=int(endogenous.sum()),
                             n_excluded_features=int((~endogenous).sum()))


def verify_seal(seal_path: Path, protocol_path: Path, root: Path):
    """Validate all selection/prediction/protocol bindings before matrix access."""
    if not seal_path.is_file():
        raise ValueError('Prediction seal missing: no reference matrix may be opened')
    seal = json.loads(seal_path.read_text())
    rules = json.loads(protocol_path.read_text())
    required = ('nominees_path', 'nominees_sha256', 'prediction_path', 'prediction_sha256',
                'reference_protocol_sha256', 'reference_script_sha256', 'source_matrix_sha256',
                'allowed_sample')
    missing = [key for key in required if key not in seal]
    if missing:
        raise ValueError('Incomplete prediction seal: ' + ','.join(missing))
    if seal['allowed_sample'] != SAMPLE or rules['source']['sample'] != SAMPLE or rules['condition'] != 'Control':
        raise ValueError('Only Control/GSM8454314 is authorized by this script')
    if sha(protocol_path) != seal['reference_protocol_sha256'] or sha(SELF) != seal['reference_script_sha256']:
        raise ValueError('Reference code/protocol differs from prediction seal')
    if rules.get('unresolved_decisions'):
        raise ValueError('Reference protocol still has unresolved pre-unblinding decisions')
    paths = {}
    for name in ('nominees', 'prediction'):
        path = Path(seal[name + '_path'])
        if not path.is_absolute():
            path = seal_path.parent / path
        if not path.is_file() or sha(path) != seal[name + '_sha256']:
            raise ValueError(name + ' does not match prediction seal')
        paths[name] = path.resolve()
    if seal['source_matrix_sha256'] != rules['source']['matrix']['sha256']:
        raise ValueError('Matrix identity not bound consistently by prediction seal and protocol')
    for key in ('features', 'barcodes', 'identity_qc'):
        item = rules['source'][key]
        if sha(root / item['path']) != item['sha256']:
            raise ValueError('Frozen source metadata changed: ' + key)
    nominees = pd.read_csv(paths['nominees'], dtype=str)
    if not set(PAIR_COLUMNS).issubset(nominees.columns):
        raise ValueError('Nominee table requires ' + ','.join(PAIR_COLUMNS))
    if not len(nominees) or nominees[list(PAIR_COLUMNS)].isna().any().any():
        raise ValueError('Empty or incomplete nominee family')
    if nominees.pair_id.duplicated().any():
        raise ValueError('Duplicate pair_id')
    keys = nominees.apply(lambda r: tuple(sorted((r.systematic_a, r.systematic_b))), axis=1)
    if keys.duplicated().any() or (nominees.systematic_a == nominees.systematic_b).any():
        raise ValueError('Duplicate unordered pair or self pair')
    return seal, rules, nominees


def run_reference(args) -> None:
    root = args.root.resolve()
    protocol_path = (args.protocol or root / 'reference_protocol.json').resolve()
    seal_path = args.prediction_seal.resolve()
    seal, rules, nominees = verify_seal(seal_path, protocol_path, root)
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError('Refuse to overwrite a prior unblinding directory')
    out.mkdir(parents=True, exist_ok=True)
    access_path = out / 'reference_access_log.jsonl'
    event(access_path, event='seal_verified_before_matrix_access', sample=SAMPLE,
          prediction_seal_sha256=sha(seal_path), nominees_sha256=seal['nominees_sha256'],
          protocol_sha256=sha(protocol_path), script_sha256=sha(SELF),
          n_nominees=len(nominees), n_claims_per_delta=4 * len(nominees))
    source = rules['source']
    feature_rows = read_features(root / source['features']['path'])
    feature_ids = [row[0] for row in feature_rows]
    with gzip.open(root / source['barcodes']['path'], 'rt') as handle:
        source_barcodes = [line.strip() for line in handle]
    qc = pd.read_csv(root / source['identity_qc']['path'], keep_default_na=False)
    if not np.array_equal(qc.cell_barcode.to_numpy(), np.asarray(source_barcodes)):
        raise ValueError('QC cell order does not match matrix columns')
    if not qc['sample'].eq(SAMPLE).all() or not qc.condition.eq('Control').all():
        raise ValueError('Unexpected condition in source QC')
    if not pd.api.types.is_bool_dtype(qc.author_final_keep.dtype):
        raise ValueError('Frozen author QC must contain Boolean keep flags')
    group_all = qc.genotype_barcode.astype(str).map(decode_barcode).to_numpy(dtype=str)
    focals = sorted(set(nominees.systematic_a) | set(nominees.systematic_b))
    selected = np.flatnonzero(qc.author_final_keep.to_numpy(dtype=bool) & np.isin(group_all, focals + ['__WT__']))
    group_ids = group_all[selected]
    allowed = {g: set() for g in focals}
    for row in nominees.itertuples():
        allowed[row.systematic_b].add(row.systematic_a)
        allowed[row.systematic_a].add(row.systematic_b)
    matrix = root / source['matrix']['path']
    if sha(matrix) != seal['source_matrix_sha256']:
        raise ValueError('Raw matrix hash mismatch; no readout extraction performed')
    event(access_path, event='nominated_Control_RNA_extraction_started', matrix_sha256=sha(matrix),
          n_selected_cells=len(selected), n_nominees=len(nominees),
          scope='nominated reciprocal readouts only; full endogenous library denominator; no NaCl')
    raw, library, dimensions = selective_matrix_extract(
        matrix, feature_ids, len(source_barcodes), selected, group_ids, focals, allowed,
        set(rules['normalization']['excluded_exact_feature_ids']))
    if not np.all(np.maximum(raw, 0).sum(axis=1) <= library):
        raise AssertionError('Nominated endogenous counts exceed the full endogenous library')
    np.savez_compressed(out / 'nominated_Control_readouts.npz', raw_umi=raw, library_umi=library,
                        cell_ids=np.asarray(source_barcodes)[selected], source_columns0=selected,
                        genotype_systematic=group_ids,
                        genotype_barcode=qc.genotype_barcode.to_numpy(dtype=str)[selected],
                        readouts=np.asarray(focals),
                        unplanned_combination_sentinel=np.asarray(-1))
    group_moments = {}
    moment_rows = []
    for j, readout in enumerate(focals):
        groups = ['__WT__'] + sorted(allowed[readout])
        for group in groups:
            ix = group_ids == group
            item = moments(raw[ix, j], library[ix])
            group_moments[group, readout] = item
            moment_rows.append(dict(genotype=group, readout=readout, **item))
    pd.DataFrame(moment_rows).to_csv(out / 'nominated_group_readout_moments.csv', index=False)
    direction_rows, pair_rows = [], []
    for delta in [rules['primary_delta_log2']] + rules['sensitivity_delta_log2']:
        rows = []
        for row in nominees.itertuples():
            for orientation, focal, readout in (
                ('A_to_B', row.systematic_a, row.systematic_b),
                ('B_to_A', row.systematic_b, row.systematic_a),
            ):
                item = direction_test(group_moments[focal, readout], group_moments['__WT__', readout],
                                      delta, rules['applicability_qc'])
                rows.append(dict(pair_id=row.pair_id, delta_log2=delta, orientation=orientation,
                                 focal=focal, readout=readout, **item))
        table = pd.DataFrame(rows)
        n_directions = len(table)
        corrected = holm(np.r_[table.p_effect.to_numpy(), table.p_equivalence.to_numpy()])
        table['q_effect_holm'] = corrected[:n_directions]
        table['q_equivalence_holm'] = corrected[n_directions:]
        table['effect_supported'] = table.q_effect_holm.le(rules['alpha'])
        table['equivalence_supported'] = table.q_equivalence_holm.le(rules['alpha'])
        table['family_n_claims'] = 4 * len(nominees)
        direction_rows.extend(table.to_dict('records'))
        indexed = {(r.pair_id, r.orientation): r for r in table.itertuples()}
        for row in nominees.itertuples():
            ab, ba = indexed[row.pair_id, 'A_to_B'], indexed[row.pair_id, 'B_to_A']
            category, direction = pair_category(ab.effect_supported, ab.equivalence_supported,
                                                ba.effect_supported, ba.equivalence_supported)
            pair_rows.append(dict(pair_id=row.pair_id, target_a=row.target_a, target_b=row.target_b,
                                  systematic_a=row.systematic_a, systematic_b=row.systematic_b,
                                  delta_log2=delta, category=category, reference_direction=direction,
                                  resolved=direction != 0,
                                  both_directions_measurable=bool(ab.eligible and ba.eligible),
                                  A_to_B_effect_holm=ab.q_effect_holm, A_to_B_eq_holm=ab.q_equivalence_holm,
                                  B_to_A_effect_holm=ba.q_effect_holm, B_to_A_eq_holm=ba.q_equivalence_holm,
                                  A_to_B_effect_sign=ab.effect_sign, B_to_A_effect_sign=ba.effect_sign))
    pd.DataFrame(direction_rows).to_csv(out / 'direction_reference_tests.csv', index=False)
    pairs = pd.DataFrame(pair_rows)
    pairs.to_csv(out / 'pair_reference_ledger.csv', index=False)
    categories = pairs.groupby(['delta_log2', 'category']).size().rename('n_pairs').reset_index()
    categories.to_csv(out / 'reference_category_counts.csv', index=False)
    summary = dict(source_sample=SAMPLE, condition='Control', n_nominees=len(nominees),
                   n_claims_per_delta=4 * len(nominees), dimensions=dimensions,
                   primary_delta_log2=rules['primary_delta_log2'],
                   category_counts=categories.to_dict('records'),
                   prediction_seal_sha256=sha(seal_path), protocol_sha256=sha(protocol_path),
                   script_sha256=sha(SELF), raw_matrix_sha256=seal['source_matrix_sha256'],
                   no_threshold_changes=True, prediction_values_read=False, NaCl_expression_read=False,
                   biological_scope=rules['biological_scope'], completed_utc=utc())
    save_json(out / 'reference_summary.json', summary)
    event(access_path, event='nominated_Control_reference_complete',
          predictions_numerically_read=False, NaCl_expression_read=False,
          reference_ledger_sha256=sha(out / 'pair_reference_ledger.csv'))
    print(json.dumps(summary, indent=2, allow_nan=False))


def selftest(output: Path) -> None:
    """Known algebra/oracle checks only; never call any GSE source reader."""
    checks = []
    # Independent SciPy oracle for one-group Welch boundary and sample reversal.
    errors = []
    for r in (2 ** -.5, 1., 2 ** .5):
        b = boundary(r, 37, 12.0, 4.0, 103, 10.0, 9.0)
        oracle = stats.ttest_ind_from_stats(12., 2., 37, r * 10., r * 3., 103,
                                            equal_var=False, alternative='greater')
        errors.append(abs(b['upper_tail'] - oracle.pvalue))
        reverse = boundary(1 / r, 103, 10., 9., 37, 12., 4.)
        assert abs(b['upper_tail'] - reverse['lower_tail']) < 1e-13
    assert max(errors) < 1e-13
    checks.append(dict(name='scipy_Welch_and_reversal_oracle', max_error=max(errors)))
    exact = boundary(1., 20, 2., 4., 100, 2., 9.)
    assert exact['t'] == 0 and exact['upper_tail'] == .5 and exact['lower_tail'] == .5
    assert abs(exact['variance'] - .29) < 1e-14
    checks.append(dict(name='known_zero_contrast', t=exact['t'], variance=exact['variance']))
    p = [.03, .001, .01, 1.]
    expected = [.06, .004, .03, 1.]
    assert np.allclose(holm(p), expected, atol=1e-15)
    assert np.array_equal(holm([1., 1., 1., 1.]), np.ones(4))
    checks.append(dict(name='Holm_hand_calculation_full_family', input=p, expected=expected))
    rules = dict(min_focal_cells=20, min_WT_cells=100,
                 min_focal_detected_cells=5, min_WT_detected_cells=10)
    def m(mu, va, n=1000, detected=1000):
        return dict(n=n, detected=detected, finite_library=True, observed=True, mean=mu, variance=va)
    equiv = direction_test(m(10., 1.), m(10., 1.), .5, rules)
    substantial = direction_test(m(20., 1.), m(10., 1.), .5, rules)
    down = direction_test(m(4., 1.), m(10., 1.), .5, rules)
    constant = direction_test(m(10., 0.), m(10., 1.), .5, rules)
    sparse = direction_test(m(1., 1., n=20, detected=4), m(10., 1.), .5, rules)
    uncertain = direction_test(m(10., 1000., n=20, detected=20), m(10., 1000., n=100, detected=100), .5, rules)
    assert equiv['p_equivalence'] < 1e-30 and equiv['p_effect'] == 1.
    assert substantial['p_effect'] < 1e-30 and substantial['p_equivalence'] > .99
    assert down['p_effect'] < 1e-30 and down['effect_sign'] == 'down'
    assert constant['p_effect'] == constant['p_equivalence'] == 1.
    assert sparse['p_effect'] == sparse['p_equivalence'] == 1.
    assert uncertain['p_effect'] > .05 and uncertain['p_equivalence'] > .05
    assert pair_category(True, False, False, True) == ('A_to_B_scale_qualified', 1)
    assert pair_category(True, False, False, False) == ('A_effect_reverse_unresolved', 0)
    assert pair_category(True, False, True, False) == ('bidirectional_effect', 0)
    assert pair_category(False, True, False, True) == ('both_within_margin', 0)
    checks.append(dict(name='effect_equivalence_degeneracy_sparse_uncertainty_categories', passed=True))
    # Tiny synthetic source verifies complete library, excluded tags/reporters,
    # ignored cells, and unread unplanned readout/genotype combinations.
    with tempfile.TemporaryDirectory() as temp:
        matrix = Path(temp) / 'synthetic.mtx.gz'
        content = ('%%MatrixMarket matrix coordinate integer general\n% synthetic\n6 3 14\n'
                   '1 1 2\n2 1 8\n3 1 50\n4 1 30\n5 1 20\n6 1 3\n'
                   '1 2 9\n2 2 1\n3 2 5\n5 2 1\n'
                   '1 3 7\n2 3 8\n3 3 6\n5 3 9\n')
        with gzip.open(matrix, 'wt') as handle:
            handle.write(content)
        names = ['YREAD', 'YOTHER', 'bc_YFOCAL', WT[0], 'YUNPLANNED', 'YMN477_ygmc2_Rep']
        raw, lib, dims = selective_matrix_extract(matrix, names, 3, [0, 1],
            ['YFOCAL', '__WT__'], ['YREAD', 'YUNPLANNED'],
            {'YREAD': {'YFOCAL'}, 'YUNPLANNED': {'YELSE'}},
            set(WT) | {'YMN477_ygmc2_Rep'})
        assert np.array_equal(lib, [30, 11])
        assert np.array_equal(raw, [[2, -1], [9, 1]])
        assert abs(moments(raw[:1, 0], lib[:1])['mean'] - 10000 * 2 / 30) < 1e-12
        assert not moments(np.array([-1, -1]), np.array([10, 10]))['observed']
        checks.append(dict(name='synthetic_selective_extraction_and_full_denominator', library=lib.tolist(),
                           raw=raw.tolist(), dimensions=dims))
        try:
            verify_seal(Path(temp) / 'absent.json', Path(temp) / 'absent_protocol.json', Path(temp))
        except ValueError as error:
            assert 'Prediction seal missing' in str(error)
        else:
            raise AssertionError('Missing seal accepted')
    checks.append(dict(name='missing_seal_stops_before_protocol_or_matrix', passed=True))
    result = dict(scope='synthetic algebra only; no new GSE274661 RNA readout accessed',
                  script_sha256=sha(SELF), passed=True, checks=checks, completed_utc=utc())
    save_json(output, result)
    print(json.dumps(result, indent=2, allow_nan=False))


def audit_legacy(base: Path, output: Path) -> None:
    """Parity against already-developed Dixit compact and archived guide p values."""
    protocol = json.loads((base / 'metadata/reference_protocol.json').read_text())
    data = np.load(base / 'results/lowmoi_focal_counts.npz')
    reported = pd.read_csv(base / 'results/lowmoi_all_guide_effects.csv')
    genes = list(data['genes'])
    channels = sorted(set(data['channels']))
    expr = 1e4 * data['raw_umi'].astype(float) / data['library_umi'][:, None]
    cmask = data['kinds'] == 'control'
    n0 = np.asarray([np.sum(cmask & (data['channels'] == s)) for s in channels])
    weights = n0 / n0.sum()
    cache = {}
    for group in ['__WT__'] + sorted(set(data['guide_ids'][data['kinds'] == 'single'])):
        mask = cmask if group == '__WT__' else data['guide_ids'] == group
        for j, readout in enumerate(genes):
            ix = [mask & (data['channels'] == s) for s in channels]
            cache[group, readout] = tuple(np.asarray([func(v) for v in ix]) for func in (
                lambda v: np.sum(v), lambda v: expr[v, j].mean(),
                lambda v: expr[v, j].var(ddof=1), lambda v: np.sum(data['raw_umi'][v, j] > 0)))
    max_error = 0.; eligible_n = 0
    for row in reported.itertuples():
        n1, m1, v1, d1 = cache[row.guide, row.readout]
        n0_, m0, v0, d0 = cache['__WT__', row.readout]
        eligible = (n1.sum() >= protocol['guide_metadata_min_total_n'] and
                    n1.min() >= protocol['guide_metadata_min_channel_n'] and
                    d1.sum() >= protocol['guide_min_detected_pooled'] and
                    d0.min() >= protocol['control_min_detected_per_channel'] and
                    (m1 > 0).all() and (m0 > 0).all() and (v1 > 0).all() and (v0 > 0).all())
        if bool(row.eligible) != bool(eligible):
            raise AssertionError('Old eligibility mismatch')
        up = down = eq = 1.
        if eligible:
            lo = boundary(2 ** (-row.delta_log2), n1, m1, v1, n0_, m0, v0, weights)
            hi = boundary(2 ** row.delta_log2, n1, m1, v1, n0_, m0, v0, weights)
            down, up, eq = lo['lower_tail'], hi['upper_tail'], max(lo['upper_tail'], hi['lower_tail'])
            eligible_n += 1
        max_error = max(max_error, abs(up - row.p_up), abs(down - row.p_down), abs(eq - row.p_equivalence))
    assert max_error < 1e-12
    result = dict(scope='OLD Dixit compact only; no new GSE274661 RNA accessed',
                  passed=True, n_rows=len(reported), n_eligible_rows=eligible_n,
                  max_p_difference=max_error, legacy_compact_sha256=sha(base / 'results/lowmoi_focal_counts.npz'),
                  legacy_report_sha256=sha(base / 'results/lowmoi_all_guide_effects.csv'),
                  script_sha256=sha(SELF), completed_utc=utc())
    save_json(output, result)
    print(json.dumps(result, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    run = subs.add_parser('run')
    run.add_argument('--root', type=Path, default=ROOT)
    run.add_argument('--protocol', type=Path)
    run.add_argument('--prediction-seal', type=Path, required=True)
    run.add_argument('--output', type=Path, required=True)
    test = subs.add_parser('selftest')
    test.add_argument('--output', type=Path, default=ROOT / 'reference_preseal_selfcheck.json')
    old = subs.add_parser('audit-legacy')
    old.add_argument('--base', type=Path, required=True)
    old.add_argument('--output', type=Path, default=ROOT / 'reference_legacy_dixit_audit.json')
    args = parser.parse_args()
    if args.command == 'run':
        run_reference(args)
    elif args.command == 'selftest':
        selftest(args.output)
    else:
        audit_legacy(args.base, args.output)


if __name__ == '__main__':
    main()
