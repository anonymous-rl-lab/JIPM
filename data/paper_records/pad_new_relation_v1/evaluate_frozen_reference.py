"""Evaluate the predeclared trial without selecting models or thresholds."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from verify_trial_seal import verify

ROOT = Path(__file__).resolve().parent
METHODS = ['AJ', 'A_match', 'A_rbf', 'PaD', 'J', 'P_only', 'D_only']


def main():
    verify()
    out = ROOT/'evaluation'
    out.mkdir(exist_ok=True)
    p = pd.read_csv(ROOT/'predictions/frozen_predictions.csv')
    c = pd.read_csv(ROOT/'predictions/frozen_conditions.csv')
    r = pd.read_csv(ROOT/'reference_control_results/pair_reference_ledger.csv')
    tests = pd.read_csv(ROOT/'reference_control_results/direction_reference_tests.csv')
    assert set(p.pair_id)==set(c.pair_id)==set(r.pair_id)
    merged = r.merge(p, on=['pair_id','target_a','target_b'], validate='many_to_one')
    merged = merged.merge(c.drop(columns=['target_a','target_b','fold']), on='pair_id', validate='many_to_one')
    merged['is_primary_delta'] = merged.delta_log2.eq(.5)
    for name in METHODS:
        merged[name+'_correct'] = (merged.reference_direction.ne(0) & merged[name+'_sign'].eq(merged.reference_direction))
    merged.to_csv(out/'all_pairs_all_declared_deltas.csv', index=False)
    primary = merged[merged.is_primary_delta].copy()
    assert len(primary)==len(p)
    primary.to_csv(out/'primary_all_pairs.csv', index=False)
    performance, contrasts, mechanisms, leaveout = [], [], [], []
    for delta, table in merged.groupby('delta_log2'):
        groups = {'all':table, 'AJ_C_D':table[table.AJ_C_D], 'AJ_C_P':table[table.AJ_C_P]}
        for scope, group in groups.items():
            resolved = group[group.reference_direction.ne(0)]
            n = len(resolved)
            for model in METHODS:
                correct = int(resolved[model+'_correct'].sum())
                zeros = int(resolved[model+'_sign'].eq(0).sum())
                performance.append(dict(delta_log2=delta, scope=scope, model=model,
                    nominated=len(group), reference_qualified=n, reference_unresolved=len(group)-n,
                    correct=correct, incorrect=n-correct-zeros, model_zero=zeros,
                    accuracy_if_reference_qualified=correct/n if n else None,
                    reference_coverage=n/len(group) if len(group) else None))
            for base in ['A_match','A_rbf','PaD','J','P_only','D_only']:
                ac = resolved.AJ_correct; bc = resolved[base+'_correct']
                valid = resolved.AJ_sign.ne(0)&resolved[base+'_sign'].ne(0)
                contrasts.append(dict(delta_log2=delta, scope=scope, candidate='AJ', comparator=base,
                    nominated=len(group), reference_qualified=n,
                    both_correct=int((ac & bc & valid).sum()), repair=int((ac & ~bc & valid).sum()),
                    harm=int((~ac & bc & valid).sum()), both_wrong=int((~ac & ~bc & valid).sum()),
                    model_zero=int((~valid).sum()),
                    net_repair=int((ac & ~bc & valid).sum()-(~ac & bc & valid).sum())))
        for side in ['D','P']:
            group = table[table['AJ_C_'+side]]
            resolved = group[group.reference_direction.ne(0)]
            good = int(resolved.AJ_correct.sum())
            mechanisms.append(dict(delta_log2=delta, condition='AJ_C_'+side, nominated=len(group),
                reference_qualified=len(resolved), correct_actual_context=good,
                incorrect_actual_context=len(resolved)-good, reference_unresolved=len(group)-len(resolved),
                actual_vs_opposite_mean_reference_net=2*good-len(resolved)))
        valid = table[table.reference_direction.ne(0)]
        for gene in sorted(set(valid.target_a)|set(valid.target_b)):
            sub = valid[~(valid.target_a.eq(gene)|valid.target_b.eq(gene))]
            for base in ['A_match','A_rbf']:
                leaveout.append(dict(delta_log2=delta, omitted_gene=gene, n_remaining=len(sub),
                    AJ_correct=int(sub.AJ_correct.sum()), comparator=base,
                    comparator_correct=int(sub[base+'_correct'].sum()),
                    net_accuracy_count=int(sub.AJ_correct.sum()-sub[base+'_correct'].sum())))
    pd.DataFrame(performance).to_csv(out/'model_performance.csv', index=False)
    pd.DataFrame(contrasts).to_csv(out/'paired_comparisons.csv', index=False)
    pd.DataFrame(mechanisms).to_csv(out/'mechanism_validation_counts.csv', index=False)
    pd.DataFrame(leaveout, columns=['delta_log2','omitted_gene','n_remaining','AJ_correct','comparator','comparator_correct','net_accuracy_count']).to_csv(out/'fixed_prediction_leave_one_gene_out.csv', index=False)
    probes = pd.read_csv(ROOT/'predictions/frozen_probes.csv')
    core = primary[primary.AJ_C_D | primary.AJ_C_P].copy()
    core = core.merge(probes[probes.model.eq('AJ')].drop(columns=['target_a','target_b','fold','model']), on='pair_id', validate='one_to_one')
    for orient in ['A_to_B','B_to_A']:
        t = tests[tests.delta_log2.eq(.5)&tests.orientation.eq(orient)].drop(columns=['delta_log2','orientation'])
        t = t.rename(columns={x:orient+'_'+x for x in t.columns if x!='pair_id'})
        core=core.merge(t,on='pair_id',validate='one_to_one')
    core.to_csv(out/'primary_predefined_mechanism_cases.csv', index=False)
    test_primary = tests[tests.delta_log2.eq(.5)]
    diagnostic = dict(n_direction_claims=len(test_primary),
        eligible_directions=int(test_primary.eligible.sum()),
        ineligible_directions=int((~test_primary.eligible).sum()),
        effect_supported_directions=int(test_primary.effect_supported.sum()),
        equivalence_supported_directions=int(test_primary.equivalence_supported.sum()),
        ineligible_reason_counts=test_primary.loc[~test_primary.eligible,'eligibility_reason'].value_counts().to_dict(),
        both_directions_measurable_pairs=int(primary.both_directions_measurable.sum()))
    summary=dict(primary_reference_delta=.5, nominee_pairs=len(p),
        reference_qualified=int(primary.resolved.sum()), reference_unresolved=int((~primary.resolved).sum()),
        primary_category_counts=primary.category.value_counts().to_dict(),
        primary_performance=[x for x in performance if x['delta_log2']==.5 and x['scope']=='all'],
        primary_mechanism_counts=[x for x in mechanisms if x['delta_log2']==.5],
        primary_comparisons=[x for x in contrasts if x['delta_log2']==.5 and x['scope']=='all'],
        predeclared_sensitivity_categories=merged.groupby(['delta_log2','category']).size().rename('pairs').reset_index().to_dict('records'),
        reference_diagnostic=diagnostic,
        primary_interpretation=('No qualified directional reference: accuracy and mechanism validation are not estimable.' if not primary.resolved.any() else 'Conditional cell-sampling reference only; assess fixed subset coverage separately.'),
        no_new_fitting_or_threshold_selection=True)
    (out/'evaluation_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
