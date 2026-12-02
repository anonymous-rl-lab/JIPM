"""Nominate new pairs and predict without opening any new RNA readout.

Only genotype-level coverage, historical relationship identities, original P
inputs, and actual Costanzo fitness measurements enter this preparation step.
All directions use canonical a,b: score > 0 denotes a -> b.
"""
from pathlib import Path
from itertools import combinations
from datetime import datetime, timezone
import hashlib
import json
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from pad_new_relation_v1.input_restore.legacy_p_encoder import encode_legacy_p, gene_fold_mapping
from pad_new_relation_v1.adapter import encode_costanzo_d
from pad_new_relation_v1.model_suite.predict import FrozenSuite, signs, MODEL_NAMES


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pair(a, b):
    return '|'.join(sorted((str(a), str(b))))


def main():
    if (ROOT/'protocol/prediction_seal.json').exists():
        raise RuntimeError('Prediction seal already exists; do not overwrite this frozen trial.')
    out = ROOT/'predictions'
    out.mkdir(exist_ok=True)
    roster_path = ROOT/'input_restore/legacy_P_recovery/legacy_567_gene_fold_orf.csv'
    history_path = ROOT/'input_restore/legacy_P_recovery/known_historical_P_and_reference_exclusion_567.csv'
    coverage_path = ROOT/'gse274661/condition_gene_coverage.csv'
    raw_path = ROOT/'inputs/costanzo/matched_records.tsv'
    roster = pd.read_csv(roster_path)
    fold_of = gene_fold_mapping()
    assert dict(zip(roster.gene, roster.fold)) == fold_of
    gene_of_orf = dict(zip(roster.ORF, roster.gene))
    history = pd.read_csv(history_path)
    excluded = set(history.pair)
    extra_sources = []

    # Historical outcomes are not read. Only pair identity columns are opened.
    csv_sources = [
        (ROOT.parent/'pad_review_sources/PaD_Paper_v36/experiments/data/jonikas/KEGG.csv', ('a', 'b')),
        (ROOT.parent/'pad_opt_sources/v6/PaD/studies/gb37/costanzo47/data/pairs.csv', ('u', 'v')),
    ]
    for path, cols in csv_sources:
        ids = pd.read_csv(path, usecols=list(cols))
        for a, b in ids.itertuples(index=False, name=None):
            aa, bb = gene_of_orf.get(a, a), gene_of_orf.get(b, b)
            extra_sources.append(dict(pair_id=pair(aa, bb), source=str(path.relative_to(ROOT.parent))))
    for path in sorted((ROOT.parent/'pad_opt_sources/v6/PaD/studies/gb37').glob('hsp12_*/inputs/expression.npz')):
        with np.load(path, allow_pickle=False) as z:
            for a, b in zip(z['u'], z['v']):
                aa, bb = gene_of_orf.get(a, a), gene_of_orf.get(b, b)
                extra_sources.append(dict(pair_id=pair(aa, bb), source=str(path.relative_to(ROOT.parent))))
    extra = pd.DataFrame(extra_sources).drop_duplicates().sort_values(['pair_id', 'source'])
    extra.to_csv(ROOT/'nomination/additional_history_identity_exclusion.csv', index=False)
    extra_excluded = set(extra.pair_id)
    excluded |= extra_excluded

    cov = pd.read_csv(coverage_path)
    genes = cov[(cov.Control >= 20) & cov.gene.isin(fold_of)].copy()
    genes['fold'] = genes.gene.map(fold_of).astype(int)
    assert genes.gene.is_unique
    assert all(gene_of_orf[o] == g for g, o in zip(genes.gene, genes.systematic))
    genes = genes.sort_values('gene').reset_index(drop=True)
    genes.to_csv(ROOT/'nomination/control20_old_fold_gene_candidates_final.csv', index=False)
    gi = genes.set_index('gene')
    rows = []
    for a, b in combinations(genes.gene, 2):
        if fold_of[a] != fold_of[b]:
            continue
        pid = pair(a, b)
        rows.append(dict(pair_id=pid, target_a=a, target_b=b,
            systematic_a=gi.loc[a, 'systematic'], systematic_b=gi.loc[b, 'systematic'],
            fold=fold_of[a], n_cells_a=int(gi.loc[a, 'Control']), n_cells_b=int(gi.loc[b, 'Control']),
            historical_pair_excluded=pid in excluded,
            main_history_excluded=pid in set(history.pair), additional_history_excluded=pid in extra_excluded))
    ledger = pd.DataFrame(rows).sort_values('pair_id').reset_index(drop=True)

    raw = pd.read_csv(raw_path, sep='\t')
    raw = raw[raw['Arraytype/Temp'].eq('DMA30')].copy()
    raw['u'] = raw['Query Strain ID'].str.split('_').str[0].map(gene_of_orf)
    raw['v'] = raw['Array Strain ID'].str.split('_').str[0].map(gene_of_orf)
    assert raw[['u', 'v']].notna().all().all()
    raw['pair_id'] = [pair(a, b) for a, b in zip(raw.u, raw.v)]
    raw['plain_allele_identity_matches'] = (raw.u.eq(raw['Query allele name'].str.upper())
        & raw.v.eq(raw['Array allele name'].str.upper()))
    raw[~raw.plain_allele_identity_matches].to_csv(ROOT/'nomination/nonmatching_allele_records_excluded.csv', index=False)
    all_group = raw.groupby('pair_id').agg(n_ORF_matched_records=('source_line','size'),
        n_plain_allele_records=('plain_allele_identity_matches','sum'))
    # Retain the original exact allele-name contract. A suppressor allele is
    # not silently relabelled as the ordinary deletion using its ORF.
    raw = raw[raw.plain_allele_identity_matches].copy()
    rename = {'Query single mutant fitness (SMF)':'a', 'Array SMF':'b',
        'Double mutant fitness':'z', 'Double mutant fitness standard deviation':'sd',
        'P-value':'p', 'Genetic interaction score (ε)':'epsilon', 'Arraytype/Temp':'environment'}
    records = raw.rename(columns=rename)
    nums = ['a', 'b', 'z', 'sd', 'p', 'epsilon']
    for col in nums:
        records[col] = pd.to_numeric(records[col], errors='coerce')
    records['complete_finite'] = np.isfinite(records[nums].to_numpy()).all(axis=1)
    records['valid_measurement'] = (records.complete_finite & records.a.gt(0) & records.b.gt(0)
        & records.sd.ge(0) & records.p.between(0, 1))
    group = records.groupby('pair_id').agg(n_measured_records=('source_line','size'),
        n_complete_valid_records=('valid_measurement','sum'),
        n_query_orientations=('u','nunique'))
    ledger = ledger.merge(group, how='left', left_on='pair_id', right_index=True)
    ledger = ledger.merge(all_group, how='left', left_on='pair_id', right_index=True)
    for k in ['n_measured_records', 'n_complete_valid_records', 'n_query_orientations',
              'n_ORF_matched_records', 'n_plain_allele_records']:
        ledger[k] = ledger[k].fillna(0).astype(int)
    ledger['eligibility'] = np.select([
        ledger.historical_pair_excluded, ledger.n_ORF_matched_records.eq(0), ledger.n_measured_records.eq(0),
        ledger.n_complete_valid_records.ne(ledger.n_measured_records)],
        ['historical_relation', 'no_DMA30_measurement', 'no_exact_plain_deletion_measurement',
         'incomplete_or_invalid_single_double_measurement'],
        default='eligible')
    ledger.to_csv(ROOT/'nomination/all_same_fold_eligibility.csv', index=False)
    candidates = ledger[~ledger.historical_pair_excluded].copy()
    candidates.to_csv(ROOT/'nomination/new_candidate_eligibility.csv', index=False)
    nominees = ledger[ledger.eligibility.eq('eligible')].copy().reset_index(drop=True)
    nominees.to_csv(ROOT/'nomination/nominees_frozen.csv', index=False)
    selected_records = records[records.pair_id.isin(nominees.pair_id)].copy()
    selected_records.to_csv(ROOT/'nomination/actual_DMA30_records_frozen.csv', index=False)
    assert len(nominees) and nominees.pair_id.is_unique
    assert selected_records.valid_measurement.all()

    pvals, xpvals, xprvals = [], [], []
    for row in nominees.itertuples():
        p, xp, xpr = encode_legacy_p((row.target_a, row.target_b), row.fold)
        pvals.append(p);xpvals.append(xp);xprvals.append(xpr)
    pairs = list(zip(nominees.target_a, nominees.target_b))
    d = encode_costanzo_d(selected_records, pair_order=pairs)
    retained = dict(p=np.array(pvals), xp=np.array(xpvals), xpr=np.array(xprvals),
        odd=d['odd'], xd=d['xd'], xdr=d['xdr'])
    np.savez_compressed(out/'retained_new_inputs.npz', **retained,
        pair_id=nominees.pair_id.to_numpy(dtype=str), fold_ids=nominees.fold.to_numpy(dtype=int))
    d['pair_audit'].to_csv(out/'D_aggregation_audit.csv', index=False)
    suite = FrozenSuite()
    fold_ids = nominees.fold.to_numpy(dtype=int)
    assert suite.verify_endpoint_exclusion(nominees.target_a, nominees.target_b, fold_ids)
    result = suite.predict(**retained, fold_ids=fold_ids)
    predictions = nominees[['pair_id', 'target_a', 'target_b', 'fold']].copy()
    for name in MODEL_NAMES:
        predictions[name+'_score'] = result['directions'][name].to_numpy()
        predictions[name+'_sign'] = signs(result['directions'][name])
    predictions.to_csv(out/'frozen_predictions.csv', index=False, float_format='%.17g')
    conditions = pd.concat([nominees[['pair_id', 'target_a', 'target_b', 'fold']], result['conditions']], axis=1)
    conditions.to_csv(out/'frozen_conditions.csv', index=False)
    probe_frames = []
    for name, frame in result['probes'].items():
        frame = pd.concat([nominees[['pair_id', 'target_a', 'target_b', 'fold']], frame], axis=1)
        frame.insert(0, 'model', name)
        probe_frames.append(frame)
    pd.concat(probe_frames, ignore_index=True).to_csv(out/'frozen_probes.csv', index=False, float_format='%.17g')

    # Probe algebra on new inputs, still before outcome access. These checks do
    # not fit or tune anything and cannot change the nominee family.
    reverse = dict(p=-retained['p'], odd=-retained['odd'], xp=retained['xpr'],
        xpr=retained['xp'], xd=retained['xdr'], xdr=retained['xd'])
    reversed_result = suite.predict(**reverse, fold_ids=fold_ids)
    exchange_error = float(np.max(abs(result['directions'].to_numpy()+reversed_result['directions'].to_numpy())))
    ix = np.arange(len(nominees))[::7]
    subset = suite.predict(**{k:v[ix] for k,v in retained.items()}, fold_ids=fold_ids[ix])
    batch_error = float(np.max(abs(subset['directions'].to_numpy()-result['directions'].iloc[ix].to_numpy())))
    assert exchange_error < 1e-10 and batch_error < 1e-10
    nflag = {k:int(v.sum()) for k,v in conditions.items() if k.endswith(('_C_D', '_C_P'))}
    summary = dict(created_utc=datetime.now(timezone.utc).isoformat(), no_new_RNA_outcomes_read=True,
        primary_reference='GSM8454314 Control', original_fold_nodes=len(roster),
        coverage_and_roster_qualified_nodes=len(genes), all_same_fold_pairs=len(ledger),
        known_history_excluded_same_fold=int(ledger.historical_pair_excluded.sum()),
        new_candidate_pairs=len(candidates), nominee_pairs=len(nominees),
        candidate_eligibility=candidates.eligibility.value_counts().to_dict(),
        actual_input_records=len(selected_records), fold_counts=nominees.fold.value_counts().sort_index().to_dict(),
        endpoint_exclusion_passed=True, exchange_error=exchange_error, query_batch_error=batch_error,
        source_group_counts=result['conditions'].source_group.value_counts().to_dict(),
        fixed_condition_counts=nflag,
        method_disagreement_counts={name:int((signs(result['directions'].AJ)*signs(result['directions'][name])==-1).sum()) for name in MODEL_NAMES if name!='AJ'},
        primary_scope='New relationships with exact historical encoders and original endpoint-excluded fold predictors; no globally new-gene or direct regulatory-edge claim.',
        normalization_scope='D feature constants and model choices retain archived development values; no new input-batch or reference-dependent fitting.')
    (out/'pre_reference_prediction_summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    manifest_paths = [coverage_path, roster_path, history_path, raw_path, Path(__file__),
        ROOT/'nomination/nominees_frozen.csv', ROOT/'nomination/actual_DMA30_records_frozen.csv',
        ROOT/'input_restore/legacy_p_encoder.py', ROOT/'input_restore/legacy_P_recovery/legacy_P_exact_recovery.json',
        ROOT/'input_restore/legacy_P_recovery/legacy_P_formal_response_input.npz',
        ROOT/'adapter/costanzo_d_adapter.py', ROOT/'adapter/costanzo_d_fixed_constants.json',
        ROOT/'adapter/costanzo_row_features_original.py', ROOT/'model_suite/predict.py']
    manifest_paths += sorted(out.glob('*'))
    manifest_paths += sorted((ROOT/'model_suite/fold_models').rglob('*.json'))
    manifest_paths += sorted((ROOT/'model_suite/fold_models').rglob('*.npz'))
    manifest = {str(p.relative_to(ROOT)):dict(sha256=sha(p), size=p.stat().st_size) for p in manifest_paths if p.is_file()}
    (ROOT/'protocol/pre_reference_inputs_and_predictions_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
