#!/usr/bin/env python3
"""T0-defined eligibility, lawful inputs, and development labels only.

Drug-double numeric conversion is guarded by the unchanged pair partition.
This program deliberately cannot extract any test drug-double target.
"""
from __future__ import annotations
import csv
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PLAN = ROOT / 'data/source_metadata/protocol'
NTC = 'non-targeting'
DEVELOPMENT = {'train', 'development'}
TESTS = {'primary_pair_test', 'strict_gene_test', 'bridge_secondary_only'}

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def utcnow():
    return datetime.now(timezone.utc).isoformat()

def read_csv(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def write_csv(path, rows, fields=None):
    if fields is None:
        fields = list(rows[0]) if rows else []
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n')

def describe(x):
    a = np.asarray(x, dtype=float)
    if not a.size:
        return {'n': 0}
    return {'n': int(a.size), 'mean': float(a.mean()), 'std': float(a.std()),
            'quantiles': {str(q): float(np.quantile(a, q)) for q in [0, .01, .05, .25, .5, .75, .95, .99, 1]}}

def main():
    contract_file = HERE / 'qc_contract_v1.json'
    contract = json.loads(contract_file.read_text())
    expected_contract_hash = (HERE / 'qc_contract_v1.sha256').read_text().split()[0]
    assert sha(contract_file) == expected_contract_hash
    assert sha(PLAN / 'protocol_v1.json') == contract['protocol_sha256']
    source = Path(contract['raw_file'])
    assert sha(source) == contract['raw_sha256']
    genes = read_csv(PLAN / 'ATR_initial_gene_split.csv')
    pairs = read_csv(PLAN / 'ATR_initial_pair_split.csv')
    assert len(genes) == 224 and len(pairs) == 24976
    symbol_to_gene = {g['original_herken_symbol']: g for g in genes}
    gene_id_meta = {g['hgnc_id']: g for g in genes}
    pair_map = {tuple(sorted([p['hgnc_a'], p['hgnc_b']])): p for p in pairs}
    assert len(pair_map) == len(pairs)
    expected_header = ['double', 'Rep1_T0', 'Rep1_UT', 'Rep1_DRUG', 'Rep2_T0', 'Rep2_UT', 'Rep2_DRUG']
    t0_min = contract['construct_t0_min_each_rep']
    access = Counter()
    controls, singles, doubles = [], defaultdict(list), defaultdict(list)
    all_gene_guides = defaultdict(set)
    # Only T0 numerical fields are converted during the first pass.
    with gzip.open(source, 'rt') as f:
        assert f.readline().rstrip('\n').split('\t') == expected_header
        for line in f:
            s = line.rstrip('\n').split('\t')
            ident = s[0]
            ga, gb = ident.split(':')
            sa, sb = ga.split('_')[0], gb.split('_')[0]
            for sg, sym in [(ga, sa), (gb, sb)]:
                if sym in symbol_to_gene:
                    all_gene_guides[symbol_to_gene[sym]['hgnc_id']].add(sg)
            if sa == sb == NTC:
                kind, key = 'control', None
            elif sa == NTC and sb in symbol_to_gene:
                kind, key = 'single', symbol_to_gene[sb]['hgnc_id']
            elif sb == NTC and sa in symbol_to_gene:
                kind, key = 'single', symbol_to_gene[sa]['hgnc_id']
            elif sa != sb and sa in symbol_to_gene and sb in symbol_to_gene:
                kind = 'double'
                key = tuple(sorted([symbol_to_gene[sa]['hgnc_id'], symbol_to_gene[sb]['hgnc_id']]))
                assert key in pair_map
            else:
                continue
            t01, t02 = int(s[1]), int(s[4])
            access['T0_values'] += 2
            r = {'id': ident, 'guide_a': ga, 'guide_b': gb, 'symbol_a': sa, 'symbol_b': sb,
                 't01': t01, 't02': t02, 'valid': min(t01, t02) >= t0_min,
                 'kind': kind, 'key': key}
            if kind == 'control':
                controls.append(r)
            elif kind == 'single':
                r['target_guide'] = gb if sa == NTC else ga
                r['ntc_guide'] = ga if sa == NTC else gb
                r['orientation'] = 0 if sa == NTC else 1
                singles[key].append(r)
            else:
                ida = symbol_to_gene[sa]['hgnc_id']
                r['orientation'] = 0 if ida == key[0] else 1
                doubles[key].append(r)
    valid_controls = [r for r in controls if r['valid']]
    ntc_guides = {r['guide_a'] for r in valid_controls} | {r['guide_b'] for r in valid_controls}
    assert len(valid_controls) >= contract['ntc_min_constructs']
    assert len(ntc_guides) >= contract['ntc_min_distinct_guides']
    gene_qc = {}
    for gid, g in gene_id_meta.items():
        rs = singles[gid]
        valid = [r for r in rs if r['valid']]
        guides = all_gene_guides[gid]
        guide_qc = {}
        for sg in sorted(guides):
            gs = [r for r in valid if r['target_guide'] == sg]
            orientations = Counter(r['orientation'] for r in gs)
            nntc = len({r['ntc_guide'] for r in gs})
            ok = (len(gs) >= contract['single_min_constructs_each_guide'] and
                  nntc >= contract['single_min_distinct_ntc_each_guide'] and
                  min(orientations.get(0, 0), orientations.get(1, 0)) >=
                    contract['single_min_constructs_each_orientation_each_guide'])
            guide_qc[sg] = {'n_valid': len(gs), 'n_ntc': nntc, 'orientations': dict(orientations), 'eligible': ok}
        gene_qc[gid] = {**g, 'eligible': len(guides) == 2 and all(v['eligible'] for v in guide_qc.values()),
                        'n_valid_single_constructs': len(valid), 'guides': guide_qc}
    pair_qc = {}
    for key, p in pair_map.items():
        rs = doubles[key]
        valid = [r for r in rs if r['valid']]
        guides = defaultdict(set)
        for r in valid:
            for sym, sg in [(r['symbol_a'], r['guide_a']), (r['symbol_b'], r['guide_b'])]:
                guides[symbol_to_gene[sym]['hgnc_id']].add(sg)
        ori = Counter(r['orientation'] for r in valid)
        reasons = []
        if len(valid) < contract['pair_min_constructs']:
            reasons.append('fewer_than_4_constructs')
        if any(len(guides[gid]) < contract['pair_min_guides_each_gene'] for gid in key):
            reasons.append('insufficient_target_guide_coverage')
        if min(ori.get(0, 0), ori.get(1, 0)) < contract['pair_min_constructs_each_orientation']:
            reasons.append('missing_orientation')
        if not all(gene_qc[gid]['eligible'] for gid in key):
            reasons.append('single_gene_QC')
        pair_qc[key] = {**p, 'eligible': not reasons, 'n_constructs': len(valid), 'n_designed_constructs': len(rs),
                         'n_orientation_ab': ori.get(0, 0), 'n_orientation_ba': ori.get(1, 0),
                         'reason': ';'.join(reasons), 't0_rep1_min': min([r['t01'] for r in valid], default=0),
                         't0_rep2_min': min([r['t02'] for r in valid], default=0)}
    qc_counts = Counter((p['group'], str(p['eligible'])) for p in pair_qc.values())
    t0_audit = {
        'completed_at_utc': utcnow(), 'contract_sha256': expected_contract_hash,
        'original_n_genes': len(genes), 'original_n_pairs': len(pairs),
        'eligible_n_genes': sum(g['eligible'] for g in gene_qc.values()),
        'eligible_n_pairs': sum(p['eligible'] for p in pair_qc.values()),
        'group_eligibility_counts': {f'{g}:{e}': n for (g, e), n in sorted(qc_counts.items())},
        'ntc_constructs': {'designed': len(controls), 'valid': len(valid_controls), 'distinct_guides': len(ntc_guides)},
        't0_single_counts_rep1': describe([r['t01'] for rs in singles.values() for r in rs]),
        't0_single_counts_rep2': describe([r['t02'] for rs in singles.values() for r in rs]),
        't0_pair_counts_rep1': describe([r['t01'] for rs in doubles.values() for r in rs]),
        't0_pair_counts_rep2': describe([r['t02'] for rs in doubles.values() for r in rs]),
        'pair_valid_construct_histogram': dict(Counter(p['n_constructs'] for p in pair_qc.values())),
        'threshold_change': None, 'drug_numeric_fields_read_so_far': 0,
        'source_sha256': sha(source), 'gene_split_sha256': sha(PLAN / 'ATR_initial_gene_split.csv'),
        'pair_split_sha256': sha(PLAN / 'ATR_initial_pair_split.csv'), 'code_sha256': sha(__file__)
    }
    write_json(HERE / 't0_qc_audit.json', t0_audit)
    write_json(HERE / 'gene_qc.json', gene_qc)
    write_csv(HERE / 'pair_qc.csv', list(pair_qc.values()))
    # Persist the numeric-access-free QC result before touching endpoints.
    eligible = {}
    for r in valid_controls:
        eligible[r['id']] = r
    for gid, rs in singles.items():
        if gene_qc[gid]['eligible']:
            for r in rs:
                if r['valid']:
                    eligible[r['id']] = r
    for key, rs in doubles.items():
        if pair_qc[key]['eligible']:
            for r in rs:
                if r['valid']:
                    eligible[r['id']] = r
    allowed_target_groups = Counter()
    pseudo = contract['pseudocount']
    with gzip.open(source, 'rt') as f:
        next(f)
        for line in f:
            s = line.rstrip('\n').split('\t')
            r = eligible.get(s[0])
            if r is None:
                continue
            r['ut1'], r['ut2'] = int(s[2]), int(s[5])
            access['UT_values'] += 2
            may_read_drug = r['kind'] in {'control', 'single'}
            if r['kind'] == 'double':
                group = pair_map[r['key']]['group']
                may_read_drug = group in DEVELOPMENT
            if may_read_drug:
                r['drug1'], r['drug2'] = int(s[3]), int(s[6])
                access[f'DRUG_{r["kind"]}_values'] += 2
                if r['kind'] == 'double':
                    allowed_target_groups[group] += 2
            for rep in [1, 2]:
                for endpoint in ['ut', 'drug']:
                    count_key = f'{endpoint}{rep}'
                    if count_key in r:
                        r[f'{endpoint}_lr{rep}'] = math.log2((r[count_key] + pseudo) / (r[f't0{rep}'] + pseudo))
    normalization = {}
    for rep in [1, 2]:
        for endpoint in ['ut', 'drug']:
            field = f'{endpoint}_lr{rep}'
            center = float(np.median([r[field] for r in valid_controls]))
            normalization[field] = center
    for r in eligible.values():
        for field, center in normalization.items():
            if field in r:
                r[field] -= center
    single_values = {}
    for gid, rs in singles.items():
        if not gene_qc[gid]['eligible']:
            continue
        valid = [r for r in rs if r['valid']]
        values = {}
        for rep in [1, 2]:
            for endpoint in ['ut', 'drug']:
                field = f'{endpoint}_lr{rep}'
                per_guide = [np.mean([r[field] for r in valid if r['target_guide'] == sg])
                             for sg in sorted(all_gene_guides[gid])]
                values[field] = float(np.mean(per_guide))
        single_values[gid] = values
    features, targets = [], []
    for key, pq in pair_qc.items():
        p = pair_map[key]
        f = dict(pq)
        a, b = p['hgnc_a'], p['hgnc_b']
        for rep in [1, 2]:
            for endpoint in ['ut', 'drug']:
                for suffix, gid in [('a', a), ('b', b)]:
                    f[f'rep{rep}_{endpoint}_{suffix}'] = single_values.get(gid, {}).get(f'{endpoint}_lr{rep}', '')
            f[f'rep{rep}_ut_ab'] = ''
        if pq['eligible']:
            valid = [r for r in doubles[key] if r['valid']]
            for rep in [1, 2]:
                f[f'rep{rep}_ut_ab'] = float(np.mean([r[f'ut_lr{rep}'] for r in valid]))
            if p['group'] in DEVELOPMENT:
                targets.append({**p, 'n_constructs': len(valid),
                                'rep1_target': float(np.mean([r['drug_lr1'] for r in valid])),
                                'rep2_target': float(np.mean([r['drug_lr2'] for r in valid]))})
            else:
                assert p['group'] in TESTS
                assert all('drug1' not in r and 'drug2' not in r for r in valid)
        features.append(f)
    write_csv(HERE / 'features.csv', features)
    write_csv(HERE / 'development_targets.csv', targets)
    eligible_rows = [{'construct_id': r['id'], 'kind': r['kind'],
                      'hgnc_a': r['key'][0] if r['kind'] == 'double' else (r['key'] or ''),
                      'hgnc_b': r['key'][1] if r['kind'] == 'double' else '',
                      'group': pair_map[r['key']]['group'] if r['kind'] == 'double' else r['kind']}
                     for r in eligible.values()]
    write_csv(HERE / 'eligible_constructs.csv', eligible_rows)
    write_json(HERE / 'normalization.json', {'centers': normalization,
                 'definition': contract['normalization'], 'pseudocount': pseudo,
                 'ntc_eligible_constructs': len(valid_controls)})
    # Rep2 development numerical summaries intentionally omitted.
    rep1_summary = {g: describe([r['rep1_target'] for r in targets if r['group'] == g])
                    for g in ['train', 'development']}
    write_json(HERE / 'rep1_development_target_summary.json', rep1_summary)
    outputs = ['features.csv', 'development_targets.csv', 'eligible_constructs.csv', 'pair_qc.csv',
               'gene_qc.json', 't0_qc_audit.json', 'normalization.json']
    access_audit = {
        'completed_at_utc': utcnow(), 'contract_sha256': expected_contract_hash,
        'code_sha256': sha(__file__), 'source_sha256': sha(source),
        'numeric_fields_parsed': dict(access), 'drug_double_numeric_fields_by_group': dict(allowed_target_groups),
        'test_drug_numeric_fields_parsed': 0,
        'test_labels_not_extracted': sorted(TESTS),
        'rep2_development_summary_emitted': False,
        'output_sha256': {n: sha(HERE / n) for n in outputs},
        'original_split_unchanged': True
    }
    write_json(HERE / 'development_access_audit.json', access_audit)
    print(json.dumps({'t0_qc': {k: t0_audit[k] for k in ['eligible_n_genes', 'eligible_n_pairs',
          'group_eligibility_counts', 'pair_valid_construct_histogram', 'ntc_constructs']},
          'rep1_target_summary': rep1_summary,
          'test_drug_numeric_fields_parsed': 0, 'features_path': str(HERE / 'features.csv')}, indent=2))

if __name__ == '__main__':
    main()
