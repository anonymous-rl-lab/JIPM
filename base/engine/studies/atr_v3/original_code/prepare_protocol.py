#!/usr/bin/env python3
"""Prepare ATR v3 inputs, group-preserving splits, and versioned protocol.

This script reads existing measured targets only to create the explicitly
separate scoring file and per-split TRAINING label files. It does not fit or
select models. Run from any directory: python code/prepare_protocol.py.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def dump(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def gene_set(frame: pd.DataFrame, ids) -> set[str]:
    z = frame.loc[np.asarray(ids, dtype=int), ['hgnc_a', 'hgnc_b']]
    return set(z.to_numpy().ravel())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    args = ap.parse_args()
    root = args.root.resolve()
    data, proto = root / 'data', root / 'protocol'
    previous_path = proto / 'experiment_protocol_v3.json'
    previous_protocol = json.loads(previous_path.read_text()) if previous_path.exists() else {}
    previous_protocol_sha256 = sha(previous_path) if previous_path.exists() else None
    splitdir, labeldir = proto / 'splits', proto / 'training_labels'
    splitdir.mkdir(parents=True, exist_ok=True)
    labeldir.mkdir(parents=True, exist_ok=True)
    source_names = ['features.csv', 'development_targets.csv',
                    'historical_test_targets.csv', 'gene_expression.npz', 'gene_quality.csv']
    for name in source_names:
        assert (data / name).is_file(), f'Missing source: {name}'

    raw = pd.read_csv(data / 'features.csv')
    if raw['eligible'].dtype == bool:
        eligible = raw['eligible']
    else:
        b = raw['eligible'].astype(str).str.lower()
        assert set(b.unique()) <= {'true', 'false'}, 'Ambiguous eligible values'
        eligible = b.eq('true')
    feat = raw.loc[eligible].reset_index(drop=True).copy()
    assert len(feat) == 24750
    assert not any('target' in c for c in feat.columns), 'Target in feature table'
    assert not feat[['hgnc_a', 'hgnc_b']].isna().any().any()
    assert (feat.hgnc_a != feat.hgnc_b).all()
    unordered = [tuple(sorted(x)) for x in feat[['hgnc_a', 'hgnc_b']].to_numpy()]
    assert len(set(unordered)) == len(feat), 'Duplicate pair including reversed orientation'
    feat.insert(0, 'row_id', np.arange(len(feat), dtype=int))
    feat.insert(1, 'pair_id', feat.hgnc_a.astype(str) + '|' + feat.hgnc_b.astype(str))
    feat.to_csv(data / 'eligible_features.csv', index=False)

    keys = ['hgnc_a', 'hgnc_b']
    target_cols = ['rep1_target', 'rep2_target']
    target_parts = [pd.read_csv(data / n) for n in source_names[1:3]]
    available = pd.concat([z[keys + ['group'] + target_cols] for z in target_parts], ignore_index=True)
    assert not available.duplicated(keys).any(), 'Repeated target pair'
    assert len(available) == len(feat)
    target = feat[['row_id', 'pair_id'] + keys + ['gene_a', 'gene_b', 'group', 'n_constructs']].merge(
        available.rename(columns={'group': 'target_group'}), on=keys, how='left', validate='one_to_one')
    assert (target.group == target.target_group).all(), 'Target group mismatch'
    assert np.isfinite(target[target_cols].to_numpy()).all(), 'Missing/nonfinite target'
    target = target.drop(columns='target_group').sort_values('row_id').reset_index(drop=True)
    assert np.array_equal(target.row_id.to_numpy(), feat.row_id.to_numpy())
    target.to_csv(data / 'all_targets_FOR_SCORING.csv', index=False)

    main_groups = ['train', 'development', 'primary_pair_test']
    universe = feat.loc[feat.group.isin(main_groups), 'row_id'].to_numpy(dtype=int)
    main_genes = gene_set(feat, universe)
    assert len(universe) == 15750 and len(main_genes) == 178
    strict_ids = feat.loc[feat.group.eq('strict_gene_test'), 'row_id'].to_numpy(dtype=int)
    strict_genes = gene_set(feat, strict_ids)
    assert len(strict_ids) == 990 and len(strict_genes) == 45
    assert main_genes.isdisjoint(strict_genes)
    assert len(gene_set(feat, feat.row_id)) == 223
    counts = feat.groupby('group').size().astype(int).to_dict()
    assert counts == {'train':11017, 'development':2367, 'primary_pair_test':2366,
                      'strict_gene_test':990, 'bridge_secondary_only':8010}

    summaries = []
    splits = []
    for repeat, kseed in enumerate([20261128, 20261129]):
        observed = Counter()
        splitter = KFold(n_splits=5, shuffle=True, random_state=kseed)
        for fold, (train_ix, test_ix) in enumerate(splitter.split(universe)):
            outer_train = np.sort(universe[train_ix])
            outer_test = np.sort(universe[test_ix])
            inner_seed = 20270000 + 100 * repeat + fold
            rng = np.random.default_rng(inner_seed)
            perm = rng.permutation(outer_train)
            ndev = int(round(0.2 * len(outer_train)))
            inner_dev = np.sort(perm[:ndev])
            inner_train = np.sort(perm[ndev:])
            assert len(inner_train) == 10080 and len(inner_dev) == 2520
            assert len(outer_train) == 12600 and len(outer_test) == 3150
            assert set(inner_train).isdisjoint(inner_dev)
            assert set(outer_train).isdisjoint(outer_test)
            assert set(inner_train) | set(inner_dev) == set(outer_train)
            assert set(outer_train) | set(outer_test) == set(universe)
            assert gene_set(feat, inner_train) == main_genes, 'Inner train fails known-gene coverage'
            name = f'r{repeat}_f{fold}'
            split = {'name': name, 'repeat': repeat, 'fold': fold, 'kind': 'repeated_cv',
                     'universe': universe.tolist(), 'inner_train': inner_train.tolist(),
                     'inner_dev': inner_dev.tolist(), 'outer_train': outer_train.tolist(),
                     'outer_test': outer_test.tolist(), 'outer_split_seed': kseed,
                     'inner_split_seed': inner_seed,
                     'landmark_seed': 20280000 + 100 * repeat + fold}
            dump(split, splitdir / f'{name}.json')
            target.loc[target.row_id.isin(outer_train), ['row_id'] + keys + target_cols].to_csv(
                labeldir / f'{name}.csv', index=False)
            observed.update(outer_test.tolist())
            splits.append(split)
            summaries.append({k:split[k] for k in ['name','repeat','fold','kind','outer_split_seed',
                                                 'inner_split_seed','landmark_seed']} |
                             {'n_inner_train':len(inner_train), 'n_inner_dev':len(inner_dev),
                              'n_outer_train':len(outer_train), 'n_outer_test':len(outer_test),
                              'n_inner_train_genes':len(gene_set(feat,inner_train))})
        assert set(observed) == set(universe)
        assert set(observed.values()) == {1}, 'Not exactly one OOF prediction per pair per repeat'

    hist_train = feat.loc[feat.group.eq('train'),'row_id'].to_numpy(dtype=int)
    hist_dev = feat.loc[feat.group.eq('development'),'row_id'].to_numpy(dtype=int)
    hist_outer_train = np.sort(np.concatenate([hist_train,hist_dev]))
    hist_outer_test = feat.loc[~feat.group.isin(['train','development']),'row_id'].to_numpy(dtype=int)
    assert len(gene_set(feat,hist_train)) == 178
    historical = {'name':'historical_split', 'repeat':-1, 'fold':-1,
                  'kind':'historical_split_reanalysis', 'universe':feat.row_id.astype(int).tolist(),
                  'inner_train':hist_train.tolist(), 'inner_dev':hist_dev.tolist(),
                  'outer_train':hist_outer_train.tolist(), 'outer_test':hist_outer_test.tolist(),
                  'landmark_seed':20261128}
    dump(historical, splitdir/'historical_split.json')
    target.loc[target.row_id.isin(hist_outer_train), ['row_id']+keys+target_cols].to_csv(
        labeldir/'historical_split.csv',index=False)
    pd.DataFrame(summaries).to_csv(proto/'split_summary.csv',index=False)
    dump({'main_genes':sorted(main_genes),'strict_genes':sorted(strict_genes),
          'main_pair_row_ids':universe.tolist(), 'eligible_group_counts':counts}, proto/'universe.json')

    created = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    protocol = {
      'name':'PaD ATR v3 systematic rerun and stability assessment',
      'created_at_Asia_Shanghai':previous_protocol.get('created_at_Asia_Shanghai', created),
      'updated_at_Asia_Shanghai':created,
      'status':'Scientific search, splits and metrics fixed before attempt 1; numerical implementation amended after attempt 1 was interrupted without outer scoring; corrected attempt 2 has not yet started at this preparation update',
      'implementation_revision':{'number':2,'updated_at_Asia_Shanghai':created,
         'previous_protocol_sha256':previous_protocol_sha256,
         'archive':'audit/implementation_debug/attempt_1_float32_projection',
         'cause':'The first attempted run exceeded its predefined float32-basis to collapsed-predictor difference threshold (0.0005519263336808411 > 0.0002). No outer targets were scored.',
         'repair':'Use float64 Nyström whitening and feature projection, ridge fitting, and collapsed landmark coefficients; preserve the same float32 kernel-distance/value ordering in fitting and replay. Add partition/state guards and avoid stale completion reuse.',
         'scientific_grid_split_metric_change':False,
         'chronology':'This repair occurred after numerical fitting had begun. Its new manifest does not retroactively cover the first attempt.'},
      'scientific_question':'In a partially completed K562 ATR-inhibitor combination screen, does joint use of single-gene RNA and functional perturbation measurements improve held-out combination prediction beyond source-additive predictors?',
      'scope':{'primary':'New combinations among 178 genes already represented in training labels',
               'primary_pair_count':15750,'all_eligible_pair_count':24750,
               'strict_new_gene_evaluation':'Secondary historical-split diagnosis only',
               'no_required_direction_flip':True,'no_required_new_drug_or_study':True,
               'evidence_type':'Systematic reanalysis and internal out-of-fold predictive validation; not a new biological measurement or a historically untouched blind test'},
      'inputs':{'E':'Replogle K562 single-gene CRISPRi RNA: PC32 or PC64, four quality covariates per gene, self and reciprocal transcript readouts, and missingness indicators',
                'D':'Opposite-repeat untreated A, untreated B, drug-treated A, drug-treated B, and untreated AB functional measurements',
                'Y':'Target-repeat ATR-treated AB NTC-centered log2 count-change outcome; no drug-treated AB measurement enters D',
                'supervision':'Other training combinations in the target repeat provide training labels'},
      'directions':{'rep1_to_rep2':{'input_repeat':1,'target_repeat':2},
                    'rep2_to_rep1':{'input_repeat':2,'target_repeat':1},
                    'selection_policy':'Both directions independently use their own inner-development labels with the same candidate grids and common pair splits; both are reported'},
      'splitting':{'unit':'Complete unordered HGNC gene pair; measured repeats and associated guides never split across groups',
                   'repeats':2,'folds':5,'repeat_indices':[0,1],'fold_indices':[0,1,2,3,4],
                   'outer_seeds':[20261128,20261129],'inner_dev_fraction_of_outer_train':0.2,
                   'inner_seed_formula':'20270000 + 100*repeat + fold',
                   'landmark_seed_formula':'20280000 + 100*repeat + fold',
                   'n_outer_train':12600,'n_outer_test':3150,'n_inner_train':10080,'n_inner_dev':2520,
                   'historical_split':'Additional fixed historical partition; not included as an extra CV fold'},
      'preprocessing':{'selection_stage':'Fit all learned preprocessing, landmarks, and kernel maps from inner-training features only; RNA PCA uses genes represented in inner-training pairs',
                       'refit_stage':'After selecting the configuration, rebuild learned preprocessing and kernel maps on all outer-training features and refit on all outer-training labels',
                       'target_file_policy':'Model fitting reads only protocol/training_labels/<split>.csv; all_targets_FOR_SCORING.csv is reserved for the separate scoring stage',
                       'artifact_policy':'Save fitted preprocessing, selected landmark indices, normalization constants, intercepts, and landmark-coordinate coefficients (Nyström whitener multiplied into the coefficients), or a complete fitted estimator. Prediction replay must not refit preprocessing or recover an unrecorded whitener'},
      'candidate_grid':{'PC_dimensions':[32,64],'landmarks':[768,1536],
                        'E_inverse_bandwidth':[0.1,0.5], 'D_inverse_bandwidth':[1.0,2.0,4.0],
                        'bandwidth_pairs_per_PC':6,'bandwidth_pairs_across_both_PC':12,
                        'additive_E_weights':[0.1,0.5,0.9],
                        'PaD_joint_weights':[0.1,0.25,0.5,0.75,1.0],
                        'ridge_alpha':[0.0001,0.001,0.01,0.1,1.0,10.0],
                        'base_stage':'At 768 landmarks, exhaust all specified PC and E/D bandwidth pairs separately within each family; additive weight is independently searched',
                        'PaD_t_policy':'At a fixed PC, bandwidth pair and capacity, use the additive E-weight selected by the same-capacity source-additive inner-development search; then search all PaD joint weights and ridge alphas. This is an explicit search heuristic, not exhaustive PaD weight optimization.',
                        'high_capacity_promotion':'For each PC and family independently, rank distinct E/D bandwidth pairs by their best 768 inner-development result and nominate the best three. At each PC take the union of nominations from additive, ordinary joint and PaD (between three and six distinct bandwidth pairs). Evaluate ALL THREE families on every bandwidth pair in that shared 1536 union. Re-search all additive weights, PaD joint weights, and ridge alphas. PaD uses the same-capacity additive best E-weight for that bandwidth pair. This shared union is fixed by rule, not decided from outer-test results.',
                        'promotion_tie_break':'Use the same deterministic configuration ordering as final selection, while retaining only the first occurrence of each distinct E/D bandwidth pair',
                        'final_selection':'For each family, select minimum inner-development MSE across all its 768 and promoted 1536 candidates, including both PC choices; keep separate within-PC winners for factorial analyses',
                        'selection_tie_break':'Within a ridge path select the largest alpha with development MSE within 1e-10 of that path minimum. Across candidate configurations sort by exact development MSE, descending alpha, ascending numerical rank, capacity, PC, E bandwidth, D bandwidth, additive weight, joint weight, and candidate ID',
                        'single_source':'E-only and D-only search their respective bandwidths and all ridge alphas at both capacities; E-only searches both PC choices',
                        'capacity_definition':'Joint models use m landmarks; strong additive uses m landmarks per source, so total feature capacity is not smaller than the joint model',
                        'claim':'Predefined budgeted search, not a claim of globally optimal hyperparameters'},
      'comparators':['D-only RBF','E-only RBF','strong source-additive kernel','ordinary joint kernel J','PaD nonlinear joint extension'],
      'secondary_models':{'D_HGB':{'max_leaf_nodes':[15,31],'l2_regularization':[1.0,10.0],'max_iter':[200,400],'learning_rate':0.05,'min_samples_leaf':30,'early_stopping':False,'random_state':20261128,'selection':'Eight configurations, selected by inner-development MSE; refit on all outer-training rows'},
                          'natural_functional_predictor':'untreated_AB + (drug_A - untreated_A) + (drug_B - untreated_B); also include a train-only linear calibration of that scalar'},
      'numeric_audits':{'ridge_path_relative_residual_tolerance':1e-7,'basis_to_landmark_collapse_max_absolute_tolerance':1e-7,'saved_predictor_replay_and_query_swap_max_absolute_tolerance':2e-7,'kernel_distance_and_value_precision':'float32, same ordering in fitting and replay','nystrom_projection_ridge_and_collapsed_coefficient_precision':'float64','interpretation':'The basis-to-landmark collapse difference and exact saved-predictor replay difference are separate quantities and must be reported separately'},
      'evaluation':{'primary_metric':'Mean squared error on outer-test outcomes',
                    'relative_gain':'1 - MSE(candidate)/MSE(comparator)',
                    'main_comparison':'PaD versus independently tuned strong source-additive predictor',
                    'required_separate_comparisons':['J versus additive','PaD versus J','PaD versus D-only','Within-PC joint versus additive at PC32 and PC64'],
                    'repeat_aggregation':'Compute squared errors for each out-of-fold prediction and then average losses within pair across the two repeats; do not treat the two training-run predictions as two independent biological observations',
                    'uncertainty':{'draws':2000,'method':'Paired gene-node bootstrap, common node weights across models, pairs and repeat directions',
                                   'weight':'For an unordered pair of distinct genes i,j use multiplicity_i * multiplicity_j from a common resample of 178 gene nodes',
                                   'report':'Conditional percentile 95% intervals for gains; shared training and prior model-development decisions mean these are not full uncertainty intervals for the entire discovery process',
                                   'seed':20261130},
                    'stability':'Report all ten folds, two per-repeat aggregate results, both directions, distributions of gains, and per-pair loss differences; do not choose the best split or treat folds/directions as independent t-test observations',
                    'pair_benefit':'delta_i = (y_i - prediction_additive_i)^2 - (y_i - prediction_joint_i)^2',
                    'interpretation':'Stable joint-versus-additive gains support predictive value relative to the investigated finite model families; they do not prove every possible additive function is inadequate or that PaD is superior to ordinary joint models'},
      'reporting':{'retain_historical_results':True,'retain_all_outer_folds_and_both_directions':True,
                   'archive_all_candidate_development_losses':True,'archive_all_outer_predictions':True,
                   'record_implementation_corrections':True,'no_relabeling_old_data_as_new_experiments':True},
      'prepared_checks':{'eligible_pair_uniqueness':True,'complete_finite_target_merge':True,
                         'inner_training_covers_all_178_genes_in_each_fold':True,
                         'each_pair_tested_once_per_repeat':True,
                         'all_training_label_files_exclude_outer_test_rows':True}
    }
    dump(protocol,proto/'experiment_protocol_v3.json')
    checks = {'created_at_Asia_Shanghai':created,'status':'PASS',
              'eligible_count':len(feat),'main_pair_count':len(universe),'main_gene_count':len(main_genes),
              'strict_gene_count':len(strict_genes),'eligible_group_counts':counts,
              'cv_split_count':len(splits),'per_cv_split':summaries,
              'historical_counts':{'inner_train':len(hist_train),'inner_dev':len(hist_dev),
                                   'outer_train':len(hist_outer_train),'outer_test':len(hist_outer_test)},
              'no_models_fit_by_this_script':True}
    dump(checks,proto/'preparation_checks.json')
    bound = [data/n for n in source_names] + [data/'eligible_features.csv',data/'all_targets_FOR_SCORING.csv',
             Path(__file__).resolve(),proto/'experiment_protocol_v3.json',proto/'preparation_checks.json',
             proto/'split_summary.csv',proto/'universe.json'] + sorted(splitdir.glob('*.json')) + sorted(labeldir.glob('*.csv'))
    entries = []
    for p in sorted(set(bound)):
        entries.append({'path':str(p.relative_to(root)),'size_bytes':p.stat().st_size,'sha256':sha(p)})
    manifest = {'created_at_Asia_Shanghai':created,
                'scope':'Prepared data and unchanged scientific split/search policy before corrected attempt 2, after the interrupted attempt 1 numerical implementation check; not a retroactive pre-fit manifest for attempt 1',
                'implementation_revision':2,
                'prior_attempt_archive':'audit/implementation_debug/attempt_1_float32_projection',
                'historical_data_were_seen':True,
                'not_a_claim_of_historical_preregistration':True,
                'fit_code_lock':'The final fitting/scoring code and environment must receive a separate execution manifest before the corrected execution attempt starts; they are not claimed to be bound by this preparation manifest.',
                'files':entries}
    dump(manifest,proto/'pre_run_manifest.json')
    print(json.dumps(checks,ensure_ascii=False,indent=2))
    print('PRE_RUN_MANIFEST_SHA256',sha(proto/'pre_run_manifest.json'))

if __name__ == '__main__':
    main()
