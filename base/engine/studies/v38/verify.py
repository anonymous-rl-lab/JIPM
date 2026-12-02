"""Recompute v38/v39 paper endpoints from complete compact decision ledgers.

The default command replays frozen donor inference and all endpoint counts and
intervals. Continuous simulation outputs can additionally be regenerated with
refit.py; they are not replaced by rounded values or falsely called re-fits here.
"""
from pathlib import Path
import argparse
import importlib.util
import json
import sys
import tempfile
import subprocess

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from scipy.stats import beta

from compact_io import HERE, hydrate_core, hydrate_upstream, ledger, sha

UPSTREAM = None


def load_original(name, path):
    path = Path(path)
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def rebuild_donor_cache(audit):
    destination = audit.CORE / 'jonikas_background/results'
    # Every released donor CSV is a deterministic, sub-second frozen inference
    # cache. Keep its exact original bytes as hashes and regenerate those bytes.
    subprocess.run([sys.executable, str(audit.CORE / 'jonikas_background/run_background_references.py'),
                    '--out', str(destination)], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    expected = json.loads((HERE / 'validation/DONOR_OUTPUT_FINGERPRINTS.json').read_text())
    for item in expected['files']:
        audit.check('Regenerated original donor CSV SHA256 ' + item['file'], sha(destination / item['file']), item['sha256'])


def statistical(audit, out):
    d = ledger('statistical')
    audit.check('Statistical all condition records', len(d), 81920)
    audit.check('Statistical scenarios', d.scenario.nunique(), 8)
    original = load_original('original_statistical', UPSTREAM / 'pad_direction_gain_v2/run_direction_gain.py')
    reference = audit.js('statistical_v2/confirmation/summary.json')
    expected = {r['scenario']: r for r in reference['all_scenarios']}
    rows = []
    perf = []
    models = ['AJ_v2', 'B_additive', 'J_tuned', 'P_tuned', 'D_tuned', 'AJ_old_recipe', 'PaD_old_recipe', 'AJ_lambda_only']
    for scenario, g in d.groupby('scenario', sort=False):
        audit.check(f'Stat {scenario} sample count', len(g), 10240)
        audit.check(f'Stat {scenario} distinct relations', g.relation_id.nunique(), 10240)
        switch = g.AJ_v2_sign * g.B_additive_sign == -1
        actual = np.where(switch, g.AJ_v2_sign, g.B_additive_sign)
        audit.check(f'Stat {scenario} gate decisions', bool(np.array_equal(switch, g.switch)))
        audit.check(f'Stat {scenario} final decisions', bool(np.array_equal(actual, g.decision)))
        repair = (g.B_additive_sign != g.truth) & (actual == g.truth)
        harm = (g.B_additive_sign == g.truth) & (actual != g.truth)
        audit.check(f'Stat {scenario} repair flags', bool(np.array_equal(repair, g.repair)))
        audit.check(f'Stat {scenario} harm flags', bool(np.array_equal(harm, g.harm)))
        pflip = (g.P_read_actual_sign * g.P_read_mean_D_raw_sign == -1) & g.P_read_guard_eligible
        audit.check(f'Stat {scenario} guarded P flips', bool(np.array_equal(pflip, g.guarded_P_read_flip)))
        r, h, n = int(repair.sum()), int(harm.sum()), len(g)
        ns = r + h
        row = dict(scenario=scenario, n=n, switches=ns, repair=r, harm=h, net_repairs=r-h,
            coverage=ns/n, switch_accuracy=r/ns if ns else None,
            switch_accuracy_one_sided_95_lower=float(beta.ppf(.05, r, h+1)) if r else 0.,
            accuracy=float(np.mean(actual == g.truth)), baseline_accuracy=float(np.mean(g.B_additive_sign == g.truth)),
            net_accuracy_gain=(r-h)/n, raw_D_mean_accuracy=float(np.mean(g.mean_D_raw_sign == g.truth)),
            P_read_background_flips=int(g.P_read_background_flip.sum()),
            switches_with_P_read_background_flip=int((switch & g.P_read_background_flip).sum()),
            guarded_D_background_flips=int(g.guarded_D_background_flip.sum()),
            guarded_D_background_repairs=int(g.guarded_D_background_repair.sum()),
            guarded_D_background_harms=int(g.guarded_D_background_harm.sum()),
            guarded_P_read_flips=int(pflip.sum()),
            guarded_P_read_repairs=int((pflip & (g.P_read_mean_D_raw_sign != g.truth) & (g.P_read_actual_sign == g.truth)).sum()),
            guarded_P_read_harms=int((pflip & (g.P_read_mean_D_raw_sign == g.truth) & (g.P_read_actual_sign != g.truth)).sum()),
            switches_with_tuned_source_conflict=int((switch & g.tuned_source_conflict).sum()),
            switches_with_tuned_source_agreement=int((switch & g.tuned_source_agreement).sum()))
        if scenario == 'primary':
            row.update(original.bootstrap_summary(g))
        for key, value in row.items():
            wanted = expected[scenario][key]
            if isinstance(value, (float, list)):
                audit.check(f'Stat {scenario} {key}', value, wanted, 1e-14)
            else:
                audit.check(f'Stat {scenario} {key}', value == wanted)
        for model in models:
            s = g[model + '_sign']
            perf.append(dict(scenario=scenario, model=model, n=n, correct=int((s == g.truth).sum()),
                             wrong=int((s == -g.truth).sum()), abstain=int((s == 0).sum()), accuracy=float((s == g.truth).mean())))
        perf.append(dict(scenario=scenario, model='AJ_v2_decision', n=n, correct=int((actual == g.truth).sum()),
                         wrong=int((actual == -g.truth).sum()), abstain=int((actual == 0).sum()), accuracy=float((actual == g.truth).mean())))
        rows.append(row)
    pp = pd.DataFrame(perf).sort_values(['scenario', 'model']).reset_index(drop=True)
    wanted = audit.table('statistical_v2/confirmation/model_performance_summary.csv').sort_values(['scenario', 'model']).reset_index(drop=True)
    pd.testing.assert_frame_equal(pp[wanted.columns], wanted, check_exact=False, atol=1e-14, rtol=0)
    audit.check('Statistical all 72 model/condition performance cells', True)
    pd.DataFrame(rows).to_csv(out / 'statistical_all_scenarios.csv', index=False)
    pp.to_csv(out / 'statistical_model_performance.csv', index=False)
    primary = d[d.scenario == 'primary']
    per = primary.assign(correct=primary.decision == primary.truth).groupby(['encoder_fold', 'replicate_seed']).agg(
        n=('relation_id', 'size'), correct=('correct', 'sum'), switches=('switch', 'sum'))
    per.to_csv(out / 'statistical_primary_runs.csv')
    comparison_rows = []
    for comparator in ['J_tuned', 'P_tuned', 'D_tuned', 'AJ_old_recipe', 'PaD_old_recipe', 'AJ_lambda_only']:
        g = primary.copy()
        hit, before = g.decision == g.truth, g[comparator + '_sign'] == g.truth
        g['repair'], g['harm'] = hit & ~before, ~hit & before
        comparison_rows.append(dict(comparator=comparator, n=len(g), gained=int(g.repair.sum()), lost=int(g.harm.sum()),
            net_gain=float((g.repair.sum()-g.harm.sum())/len(g)), **original.bootstrap_summary(g, seed=990010+len(comparison_rows), B=5000)))
    pd.DataFrame(comparison_rows).to_csv(out / 'statistical_primary_paired_comparisons.csv', index=False)
    return {'evidence_ids': ['E04'], 'condition_records': len(d), 'unique_per_condition': 10240,
        'primary': next(r for r in rows if r['scenario'] == 'primary'), 'all_scenarios': rows,
        'correct': {m: int((primary[m + '_sign'] == primary.truth).sum()) for m in models},
        'paired_comparisons': comparison_rows,
        'verification_level': 'all-row exact decisions and original hierarchical interval code; continuous scores regenerated by refit.py',
        'scope': 'simulation-family confirmation, 8 conditions; perfect AJ, J and lambda-only comparison do not isolate an architecture-exclusive effect'}


def scm(audit, out):
    d = ledger('scm')
    audit.check('SCM condition records', len(d), 11580)
    lock = audit.js('scm/frozen_confirmation_gate.json')
    audit.check('SCM frozen threshold', lock['threshold'], .05)
    original = load_original('original_scm', UPSTREAM / 'pad_direction_gain_v2/kernel_dev/run_mechanistic_validation.py')
    expected = audit.js('scm/confirmation_result_summary.json')['summary_by_control']
    wanted_counts = {'none': (1925,3691,3699,3682,1803,46), 'hidden_P_context': (1905,1982,1984,1976,878,807), 'symmetric_D': (1921,1905,1912,1925,9,5)}
    result, rows, worlds = {}, [], None
    for control, g in d.groupby('control', sort=False):
        audit.check(f'SCM {control} N', len(g), 3860)
        ids = g.sort_values('pair_id')[['pair_id', 'truth']].reset_index(drop=True)
        if worlds is None:
            worlds = ids
        else:
            audit.check(f'SCM {control} same underlying worlds', ids.equals(worlds))
        audit.check(f'SCM {control} seeds', sorted(g.seed.unique().tolist()), lock['planned_confirmation_seeds'])
        gate = (g.sign_AJ * g.sign_B_star == -1) & g.AJ_policy_eligible
        audit.check(f'SCM {control} gated decisions', bool(np.array_equal(gate, g.newflip)))
        actual = np.where(gate, g.sign_AJ, g.sign_B_star)
        p = audit.paired(g.sign_B_star, actual, g.truth)
        got = (int((g.sign_B_star == g.truth).sum()), int((g.sign_AJ == g.truth).sum()),
               int((g.sign_J == g.truth).sum()), int((actual == g.truth).sum()), p['repairs'], p['harms'])
        audit.check(f'SCM {control} exact counts', got, wanted_counts[control])
        seed_rows = []
        for seed, s in g.groupby('seed', sort=True):
            v = audit.paired(s.sign_B_star, np.where(s.newflip, s.sign_AJ, s.sign_B_star), s.truth)
            seed_rows.append({'seed': int(seed), **v, 'switches': int(s.newflip.sum())})
        boot = original.bootstrap(seed_rows)
        for key, value in boot.items():
            if isinstance(value, (list, float)):
                audit.check(f'SCM {control} {key}', value, expected[control][key], 1e-14)
            else:
                audit.check(f'SCM {control} {key}', value, expected[control][key])
        row = dict(control=control, n=len(g), A_correct=got[0], AJ_correct=got[1], J_correct=got[2],
                   policy_correct=got[3], policy_changes=int(gate.sum()), repairs=p['repairs'], harms=p['harms'],
                   gain_pp=100*(p['repairs']-p['harms'])/len(g))
        result[control] = {**row, 'inference': boot}
        rows.append(row)
        if control == 'none':
            audit.check('SCM across-model / fixed-function overlap', int((gate & g.guarded_D_read_background_flip).sum()), 52)
    pd.DataFrame(rows).to_csv(out / 'SCM_policy_counts.csv', index=False)
    return {'evidence_ids': ['E05'], 'conditions': result, 'unique_worlds': 3860,
            'scope': 'three conditions reuse the same worlds; original bootstrap recomputed from exact seed-level outcomes'}


def fixed_path(audit, out):
    d = ledger('paths')
    audit.check('SCM path condition/model records', len(d), 23160)
    original = load_original('original_paths', UPSTREAM / 'pad_paper_v38/analysis/scm_joint_audit/run_scm_joint_audit.py')
    expected = {'AJ': {'read':(1028,1000,28), 'final':(1029,1009,20), 'both':(918,899,19)},
                'J': {'read':(1050,1023,27), 'final':(1048,1028,20), 'both':(943,924,19)}}
    rows, groups, intervals = [], {}, []
    for (control, model), g in d.groupby(['control','model'], sort=False):
        audit.check(f'Paths {control} {model} N', len(g), 3860)
        read = (g.sign_D_read_actual * g.sign_D_read_mean_P_raw == -1) & g.D_read_guard_eligible
        final = (g.sign_full_actual * g.sign_full_mean_P_raw == -1) & g.full_guard_eligible
        audit.check(f'Paths {control} {model} read flags', bool(np.array_equal(read, g.guarded_D_read_flip)))
        audit.check(f'Paths {control} {model} final flags', bool(np.array_equal(final, g.guarded_final_flip)))
        for event, mask in [('read', read), ('final', final), ('both', read & final)]:
            before = g.sign_D_read_mean_P_raw if event == 'read' else g.sign_full_mean_P_raw
            after = g.sign_D_read_actual if event == 'read' else g.sign_full_actual
            v = audit.paired(before, after, g.truth, mask)
            if control == 'none':
                audit.check(f'Paths {model} {event}', tuple(v[k] for k in ('n','repairs','harms')), expected[model][event])
            if control == 'symmetric_D':
                audit.check(f'Paths symmetric_D {model} {event}', v['n'], 0)
            rows.append(dict(control=control, model=model, event=event, denominator=3860, **v))
        for event, actual in [('raw_D_read_flip','sign_D_read_actual'), ('guarded_D_read_flip','sign_D_read_actual'),
                              ('raw_final_flip','sign_full_actual'), ('guarded_final_flip','sign_full_actual'), ('raw_vs_B_star_flip','sign_full_actual')]:
            intervals.append(dict(control=control, model=model, event=event, **original.event_stats(g, event, actual)))
        same = (g.sign_D_read_actual == g.sign_D_read_mean_P_raw) & (g.sign_D_read_actual != 0)
        raw_final = g.sign_full_actual * g.sign_full_mean_P_raw == -1
        raw = audit.paired(g.sign_full_mean_P_raw, g.sign_full_actual, g.truth, same & raw_final)
        guarded = audit.paired(g.sign_full_mean_P_raw, g.sign_full_actual, g.truth, same & final & g.D_read_guard_eligible)
        if control == 'none':
            audit.check(f'Paths {model} raw modulation repairs', raw['repairs'], 101 if model == 'AJ' else 87)
            audit.check(f'Paths {model} raw modulation harms', raw['harms'], 5 if model == 'AJ' else 4)
            audit.check(f'Paths {model} guarded same-sign modulation', tuple(guarded[k] for k in ('n','repairs','harms')), (4,4,0))
        groups[control + '_' + model] = {'raw_same_sign_modulation': raw, 'fully_guarded_same_sign_modulation': guarded}
    pd.DataFrame(rows).to_csv(out / 'SCM_same_operation_events.csv', index=False)
    pd.DataFrame(intervals).to_csv(out / 'SCM_path_event_intervals.csv', index=False)
    return {'evidence_ids':['E06','E07'], 'events':rows, 'modulation':groups, 'intervals': intervals,
            'scope':'fixed-function diagnostic; 3860 worlds reused across controls and models; pure J counterpart is descriptive',
            'continuous_path_identity_check':'performed by full refit; release result in validation/RELEASE_FULL_REFIT_AUDIT.json'}


def main():
    global UPSTREAM
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--base-root', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    audit = load_original('archived_v39_verifier', HERE / 'original_verifier_v39.py')
    manifest = HERE / 'MANIFEST.json'
    if manifest.exists():
        for item in json.loads(manifest.read_text())['files']:
            audit.check('Component SHA256 ' + item['path'], sha(HERE / item['path']), item['sha256'])
    with tempfile.TemporaryDirectory(prefix='pad_v38_replay_') as temporary:
        audit.CORE = hydrate_core(temporary, args.base_root)
        UPSTREAM = hydrate_upstream(temporary)
        rebuild_donor_cache(audit)
        result = {'status':'PASS', 'mode':'complete discrete-ledger endpoint recomputation plus frozen donor inference',
            'statistical_confirmation':statistical(audit, args.output),
            'SCM_confirmation':scm(audit, args.output),
            'fixed_path_context':fixed_path(audit, args.output),
            'measured_development':audit.measured_models(args.output),
            'Jonikas_donors':audit.donors(args.output),
            'Hsp12_decoder':audit.decoder(args.output),
            'independent_attempts':audit.real_attempts(args.output),
            'old_checkpoint_failure':audit.old_checkpoint(args.output),
            'external_baselines':audit.external_baselines(args.output),
            'historical_reports':audit.historical_reports(args.output)}
    result['evidence_ids'] = ['E04','E05','E06','E07','E08','E09','E10','E12','E14','E15','E16','E17']
    result['historical_aggregate_only_ids'] = ['E03','E11']
    result['recomputed_endpoint_groups'] = list(result)[2:-2]
    result['check_count'] = len(audit.CHECKS)
    result['model_training_performed'] = False
    result['continuous_simulation_cache'] = {'stored':'all exact decision columns; 65 full-precision score/input columns are regenerated',
        'regenerate_command':'python studies/v38/refit.py --output outputs/v38_refit --study all',
        'release_full_refit_audit':'validation/RELEASE_FULL_REFIT_AUDIT.json'}
    result['source_evidence_limits'] = {'real23_accuracy':None, 'real386_accuracy':None,
        'Dplus':'historical aggregates only; no recovered original fitter or per-instance outputs',
        'external_v36':'recovered original predictions; exact endpoint replay, not newly fitted independent evidence'}
    (args.output / 'report.json').write_text(json.dumps(result, indent=2, default=audit.native) + '\n')
    (args.output / 'checks.json').write_text(json.dumps(audit.CHECKS, indent=2, default=audit.native) + '\n')
    print(json.dumps({'status':'PASS', 'checks':len(audit.CHECKS), 'output':str(args.output), 'evidence_ids':result['evidence_ids']}))


if __name__ == '__main__':
    main()
