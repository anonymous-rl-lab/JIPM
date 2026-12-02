"""Frozen reference measurement simulation; never read PaD model predictions."""
from pathlib import Path
import importlib.util
import hashlib
import json
import math
from datetime import datetime,timezone
import numpy as np
import pandas as pd
from scipy import stats

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parents[1]/'pad_new_relation_v1'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def utc():return datetime.now(timezone.utc).isoformat()


def verify():
    seal=json.loads((ROOT/'simulation_protocol_seal.json').read_text())
    for rel,digest in seal['files'].items():
        if sha(ROOT/rel)!=digest:raise ValueError('Simulation seal mismatch: '+rel)
    if sha(OLD/'gse274661/reference_control.py')!=seal['original_reference_sha256']:
        raise ValueError('Frozen reference script changed.')
    if sha(OLD/'protocol/prediction_seal.json')!=seal['original_real_trial_seal_sha256']:
        raise ValueError('Real trial seal changed.')
    real=json.loads((OLD/'protocol/prediction_seal.json').read_text())
    for rel,digest in real['bound_files'].items():
        if sha(OLD/rel)!=digest:raise ValueError('Real bound file changed: '+rel)
    return seal


def truth_for_seed(seed,n):
    rng=np.random.default_rng(np.random.SeedSequence([seed,1]))
    classes=np.array(['A_to_B']*97+['B_to_A']*97+['bidirectional_effect']*96+['both_within_margin']*96)
    assert len(classes)==n
    rng.shuffle(classes)
    logfold=np.zeros((n,2))
    for i,cl in enumerate(classes):
        if cl in ['A_to_B','bidirectional_effect']:logfold[i,0]=rng.choice([-1.,1.])
        if cl in ['B_to_A','bidirectional_effect']:logfold[i,1]=rng.choice([-1.,1.])
    direction=np.where(classes=='A_to_B',1,np.where(classes=='B_to_A',-1,0))
    return classes,logfold,direction


def full_library(rng,q,phi,n,library_pool,depth,ideal=False):
    """Valid bounded latent proportions plus exact complete multinomial counts.

    E(raw_j / library)=q_j exactly: per-cell library is independent of Q,
    conditional counts are multinomial, and E(Q_j)=q_j. All target fractions
    sum <=.5 by support, so the other-endogenous background is always valid.
    """
    g=len(q);cap=1/(2*g)
    L=np.full(n,20000,dtype=np.int64) if ideal else rng.choice(library_pool,size=n)*depth
    assert np.all(L>0)
    Q=np.broadcast_to(q,(n,g)).copy()
    active=(q>0)&(phi>0)
    mu=q[active]/cap
    variance=phi[active]*mu*mu
    concentration=mu*(1-mu)/variance-1
    if np.any(mu>=1) or np.any(concentration<=0):
        raise ValueError('Requested mean or variance is outside fixed bounded Beta support.')
    if active.any():
        Q[:,active]=cap*rng.beta(mu*concentration,(1-mu)*concentration,size=(n,int(active.sum())))
    assert np.all(Q>=0) and np.all(Q<=cap+1e-14)
    qsum=Q.sum(axis=1)
    assert np.all(qsum<=.5+1e-14)
    raw=np.zeros((n,g),dtype=np.int64)
    remaining=L.copy();prob=np.ones(n)
    for j in range(g):
        raw[:,j]=rng.binomial(remaining,Q[:,j]/prob)
        remaining-=raw[:,j]
        prob-=Q[:,j]
    background=remaining
    complete=raw.sum(axis=1)+background
    assert np.array_equal(complete,L)
    assert np.all(background>=0)
    return raw,complete,float(qsum.max())


def group_moments(ref,raw,library,missing):
    raw=raw.copy()
    raw[:,missing]=-1
    return [ref.moments(raw[:,j],library) for j in range(raw.shape[1])]


def finite_ratio(a,b):return float(a/b) if b else None


def run_one(ref,p,cal,pairs,scenario,seed,scenario_index):
    g=len(cal['readouts']);n_pairs=len(pairs)
    classes,logfold,truth=truth_for_seed(seed,n_pairs)
    if scenario['null_only']:
        classes[:]='both_within_margin';logfold[:]=0;truth[:]=0
    rng=np.random.default_rng(np.random.SeedSequence([seed,20,scenario_index]))
    latent_rng=np.random.default_rng(np.random.SeedSequence([seed,11]))
    q=cal['q'].copy();phi=cal['latent_relative_variance'].copy()
    missing=cal['unobservable_WT'].copy()
    donors=np.flatnonzero(~missing)
    for ix in np.flatnonzero(missing):
        donor=latent_rng.choice(donors);q[ix]=q[donor];phi[ix]=phi[donor]
    donor_q=q.copy();donor_phi=phi.copy()
    if scenario['ideal']:
        q[:]=.002;phi[:]=.02;missing[:]=False
    if scenario['extra_missing_fraction']:
        available=np.flatnonzero(~missing)
        chosen=latent_rng.choice(available,size=math.ceil(len(available)*scenario['extra_missing_fraction']),replace=False)
        missing[chosen]=True
    factor=np.ones((g,g))
    for i,row in enumerate(pairs.itertuples()):
        factor[row.a_index,row.b_index]=2.**logfold[i,0]
        factor[row.b_index,row.a_index]=2.**logfold[i,1]
    np.fill_diagonal(factor,0.)
    # Truth is checked algebraically, not selected after generated data.
    ratios=[]
    for i,row in enumerate(pairs.itertuples()):
        ratios += [q[row.b_index]*factor[row.a_index,row.b_index]/q[row.b_index],
                   q[row.a_index]*factor[row.b_index,row.a_index]/q[row.a_index]]
    truth_error=float(np.max(abs(np.log2(ratios)-logfold.reshape(-1))))
    assert truth_error<1e-12
    n_wt=400 if scenario['ideal'] else int(cal['observed_WT_n'])*scenario['cell_multiplier']
    raw,L,maxprob=full_library(rng,q,phi,n_wt,cal['WT_library_pool'],scenario['depth_multiplier'],scenario['ideal'])
    wt=group_moments(ref,raw,L,missing)
    wt_probe=[]
    for j in range(g):
        wt_probe.append(dict(scenario=scenario['id'],seed=seed,readout=str(cal['readouts'][j]),
            known_mean_cp10k=float(q[j]*1e4),generated_mean_cp10k=wt[j]['mean'],
            generated_variance_cp10k=wt[j]['variance'],generated_detected=wt[j]['detected'],
            n=n_wt,missing=bool(missing[j]),
            observed_original_WT_mean_cp10k=float(cal['q'][j]*1e4),
            observed_original_WT_detected=int(cal['observed_WT_detected'][j])))
    mut=[]
    for i in range(g):
        ng=400 if scenario['ideal'] else int(cal['observed_group_n'][i])*scenario['cell_multiplier']
        raw,L,probmax=full_library(rng,q*factor[i],phi,ng,cal['all_library_pool'],scenario['depth_multiplier'],scenario['ideal'])
        maxprob=max(maxprob,probmax)
        mut.append(group_moments(ref,raw,L,missing))
    directions=[]
    for i,row in enumerate(pairs.itertuples()):
        for j,(orient,focal,readout) in enumerate([('A_to_B',row.a_index,row.b_index),('B_to_A',row.b_index,row.a_index)]):
            item=ref.direction_test(mut[focal][readout],wt[readout],p['fixed_reference']['delta_log2'],p['fixed_reference']['rules'])
            directions.append(dict(scenario=scenario['id'],seed=seed,pair_id=row.pair_id,orientation=orient,
                true_log2_ratio=float(logfold[i,j]),true_effect=bool(abs(logfold[i,j])>.5),
                true_equivalence=bool(abs(logfold[i,j])<.5),readout_missing=bool(missing[readout]),
                focal=str(cal['readouts'][focal]),readout=str(cal['readouts'][readout]),**item))
    dt=pd.DataFrame(directions)
    adjusted=ref.holm(np.r_[dt.p_effect.to_numpy(),dt.p_equivalence.to_numpy()])
    dt['effect_supported']=adjusted[:len(dt)]<=.05
    dt['equivalence_supported']=adjusted[len(dt):]<=.05
    dt['q_effect']=adjusted[:len(dt)];dt['q_equivalence']=adjusted[len(dt):]
    dt['false_effect']=dt.effect_supported & ~dt.true_effect
    dt['false_equivalence']=dt.equivalence_supported & ~dt.true_equivalence
    dt['effect_response_sign_correct']=((dt.true_log2_ratio>0)&dt.effect_sign.eq('up'))|((dt.true_log2_ratio<0)&dt.effect_sign.eq('down'))
    assert not (dt.readout_missing & (dt.eligible|dt.effect_supported|dt.equivalence_supported)).any()
    pairrows=[]
    for i,row in enumerate(pairs.itertuples()):
        ab,ba=dt.iloc[2*i],dt.iloc[2*i+1]
        category,direction=ref.pair_category(ab.effect_supported,ab.equivalence_supported,ba.effect_supported,ba.equivalence_supported)
        pairrows.append(dict(scenario=scenario['id'],seed=seed,pair_id=row.pair_id,
            true_class=classes[i],true_direction=int(truth[i]),true_log2_A_to_B=float(logfold[i,0]),
            true_log2_B_to_A=float(logfold[i,1]),reference_class=category,reference_direction=direction,
            both_readouts_observable=not (missing[row.a_index] or missing[row.b_index]),
            both_directions_eligible=bool(ab.eligible and ba.eligible)))
    pt=pd.DataFrame(pairrows)
    one=pt.true_direction.ne(0);resolved=pt.reference_direction.ne(0)
    correct=resolved&pt.reference_direction.eq(pt.true_direction)
    wrong=resolved&~pt.reference_direction.eq(pt.true_direction)
    false_dir=resolved&~one
    counts=dict(scenario=scenario['id'],seed=seed,n_pairs=n_pairs,n_claims=4*n_pairs,
        n_directional_truth=int(one.sum()),n_nondirectional_truth=int((~one).sum()),
        n_reference_resolved=int(resolved.sum()),n_resolved_on_directional_truth=int((resolved&one).sum()),
        n_correct_direction=int(correct.sum()),n_wrong_direction=int(wrong.sum()),
        n_false_direction_nondirectional=int(false_dir.sum()),n_readout_missing=int(missing.sum()),
        n_directional_truth_both_observable=int((one&pt.both_readouts_observable).sum()),
        n_directions_eligible=int(dt.eligible.sum()),n_pairs_both_directions_eligible=int(pt.both_directions_eligible.sum()),
        n_effect_truth=int(dt.true_effect.sum()),n_equivalence_truth=int(dt.true_equivalence.sum()),
        n_effect_supported=int(dt.effect_supported.sum()),n_equivalence_supported=int(dt.equivalence_supported.sum()),
        n_false_effect=int(dt.false_effect.sum()),n_false_equivalence=int(dt.false_equivalence.sum()),
        n_wrong_response_sign=int((dt.true_effect&dt.effect_supported&~dt.effect_response_sign_correct).sum()),
        n_missing_supported_claims=int((dt.readout_missing&(dt.effect_supported|dt.equivalence_supported)).sum()),
        family_any_false_claim=bool(dt.false_effect.any() or dt.false_equivalence.any()),
        direction_reference_coverage_all=float(resolved.mean()),
        one_way_reference_coverage=finite_ratio(int((resolved&one).sum()),int(one.sum())),
        correct_direction_coverage=finite_ratio(int(correct.sum()),int(one.sum())),
        conditional_reference_accuracy=finite_ratio(int(correct.sum()),int(resolved.sum())),
        wrong_direction_rate=finite_ratio(int(wrong.sum()),int(resolved.sum())),
        false_direction_on_nondirectional_truth=finite_ratio(int(false_dir.sum()),int((~one).sum())),
        false_effect_claim_rate=finite_ratio(int(dt.false_effect.sum()),int((~dt.true_effect).sum())),
        false_equivalence_claim_rate=finite_ratio(int(dt.false_equivalence.sum()),int((~dt.true_equivalence).sum())),
        effect_recall=finite_ratio(int((dt.true_effect&dt.effect_supported).sum()),int(dt.true_effect.sum())),
        equivalence_recall=finite_ratio(int((dt.true_equivalence&dt.equivalence_supported).sum()),int(dt.true_equivalence.sum())),
        max_latent_target_fraction_sum=maxprob,analytic_normalized_truth_max_error=truth_error,
        n_WT_cells=n_wt,n_total_genotype_cells=int(400*g if scenario['ideal'] else cal['observed_group_n'].sum()*scenario['cell_multiplier']))
    return counts,dt,pt,pd.DataFrame(wt_probe)


def summarize(table):
    metrics=['one_way_reference_coverage','correct_direction_coverage','conditional_reference_accuracy',
        'direction_reference_coverage_all','false_direction_on_nondirectional_truth',
        'false_effect_claim_rate','false_equivalence_claim_rate','effect_recall','equivalence_recall']
    rows=[]
    for scenario,sub in table.groupby('scenario',sort=False):
        for metric in metrics:
            vals=sub[metric].dropna().to_numpy(float)
            k=len(vals)
            mean=float(vals.mean()) if k else None
            sd=float(vals.std(ddof=1)) if k>1 else None
            se=sd/math.sqrt(k) if k>1 else None
            half=float(stats.t.ppf(.975,k-1)*se) if k>1 else None
            rows.append(dict(scenario=scenario,metric=metric,n_seeds_with_defined_metric=k,
                mean=mean,Monte_Carlo_SE=se,seed_t_interval_lower=max(0,mean-half) if half is not None else None,
                seed_t_interval_upper=min(1,mean+half) if half is not None else None,
                note='Approximate seed-level Monte Carlo interval; conditional accuracy omits undefined seeds and should also be read with pooled counts.'))
    return pd.DataFrame(rows)


def main():
    seal=verify()
    p=json.loads((ROOT/'simulation_protocol.json').read_text())
    results=ROOT/'results'
    if results.exists() and any(results.iterdir()):raise RuntimeError('Refuse to overwrite completed simulation results.')
    results.mkdir(exist_ok=True)
    log=results/'execution_log.jsonl'
    def event(**kw):
        with log.open('a') as f:f.write(json.dumps(dict(utc=utc(),**kw))+'\n')
    event(event='simulation_seal_verified',seal_sha256=sha(ROOT/'simulation_protocol_seal.json'))
    spec=importlib.util.spec_from_file_location('frozen_reference',OLD/'gse274661/reference_control.py')
    ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
    with np.load(ROOT/'calibration_WT_and_coverage.npz',allow_pickle=False) as z:cal={k:z[k].copy() for k in z.files}
    pairs=pd.read_csv(ROOT/'pair_identity_and_cell_counts.csv')
    # Write the seeded truth ledger before sampling any assay values.
    tr=[]
    for seed in p['seeds']:
        classes,fold,truth=truth_for_seed(seed,len(pairs))
        for i,row in enumerate(pairs.itertuples()):
            tr.append(dict(seed=seed,pair_id=row.pair_id,true_class=classes[i],true_direction=int(truth[i]),
                true_log2_A_to_B=float(fold[i,0]),true_log2_B_to_A=float(fold[i,1])))
    pd.DataFrame(tr).to_csv(results/'pre_sample_truth_by_seed.csv',index=False)
    event(event='independent_truth_written_before_counts',truth_sha256=sha(results/'pre_sample_truth_by_seed.csv'))
    seed_rows=[];dts=[];pts=[];wts=[]
    for si,scenario in enumerate(p['scenarios']):
        for seed in p['seeds']:
            counts,dt,pt,wt=run_one(ref,p,cal,pairs,scenario,seed,si)
            seed_rows.append(counts);dts.append(dt);pts.append(pt);wts.append(wt)
        subset=pd.DataFrame(seed_rows);subset=subset[subset.scenario.eq(scenario['id'])]
        event(event='scenario_completed',scenario=scenario['id'],seeds=len(subset),
            mean_directional_coverage=float(subset.one_way_reference_coverage.mean()) if not subset.one_way_reference_coverage.isna().all() else None,
            total_resolved=int(subset.n_reference_resolved.sum()),total_wrong=int(subset.n_wrong_direction.sum()))
        print(json.dumps(dict(scenario=scenario['id'],seeds=len(subset),
            mean_directional_coverage=float(subset.one_way_reference_coverage.mean()) if not subset.one_way_reference_coverage.isna().all() else None,
            total_resolved=int(subset.n_reference_resolved.sum()),total_wrong=int(subset.n_wrong_direction.sum()))),flush=True)
    seed_table=pd.DataFrame(seed_rows)
    seed_table.to_csv(results/'seed_level_metrics.csv',index=False)
    pd.concat(dts,ignore_index=True).to_csv(results/'all_direction_claims.csv.gz',index=False,compression='gzip')
    pd.concat(pts,ignore_index=True).to_csv(results/'all_pair_reference_calls.csv.gz',index=False,compression='gzip')
    pd.concat(wts,ignore_index=True).to_csv(results/'WT_marginal_simulation_probes.csv',index=False)
    summarize(seed_table).to_csv(results/'scenario_Monte_Carlo_summary.csv',index=False)
    compact=[]
    for scenario,sub in seed_table.groupby('scenario',sort=False):
        qualified=int(sub.n_reference_resolved.sum());correct=int(sub.n_correct_direction.sum())
        nrep=len(sub);badfamilies=int(sub.family_any_false_claim.sum())
        ci=stats.binomtest(badfamilies,nrep).proportion_ci(.95,method='exact')
        compact.append(dict(scenario=scenario,n_seeds=nrep,
            mean_directional_coverage=float(sub.one_way_reference_coverage.mean()) if not sub.one_way_reference_coverage.isna().all() else None,
            mean_overall_reference_coverage=float(sub.direction_reference_coverage_all.mean()),
            total_one_way_truth=int(sub.n_directional_truth.sum()),total_resolved=qualified,total_correct=correct,
            conditional_accuracy_pooled=finite_ratio(correct,qualified),total_wrong=int(sub.n_wrong_direction.sum()),
            false_effect_claims=int(sub.n_false_effect.sum()),false_equivalence_claims=int(sub.n_false_equivalence.sum()),
            false_direction_nondirectional=int(sub.n_false_direction_nondirectional.sum()),
            missing_supported_claims=int(sub.n_missing_supported_claims.sum()),
            mean_directions_eligible=float(sub.n_directions_eligible.mean()),
            mean_pairs_both_directions_eligible=float(sub.n_pairs_both_directions_eligible.mean()),
            mean_effect_recall=float(sub.effect_recall.mean()) if not sub.effect_recall.isna().all() else None,
            mean_equivalence_recall=float(sub.equivalence_recall.mean()),
            families_with_false_claim=badfamilies,family_false_claim_95pct_interval=[ci.low,ci.high]))
    ideal=next(r for r in compact if r['scenario']=='ideal_dense')
    accepted=bool(ideal['mean_directional_coverage']>=.95 and ideal['conditional_accuracy_pooled']>=.99
        and all(r['missing_supported_claims']==0 for r in compact))
    report=dict(completed_utc=utc(),protocol_sha256=sha(ROOT/'simulation_protocol.json'),
        seal_sha256=sha(ROOT/'simulation_protocol_seal.json'),n_scenarios=len(compact),n_families=len(seed_table),
        n_pairs_per_family=386,n_claims_per_family=1544,scenarios=compact,
        predefined_engineering_acceptance_passed=accepted,
        caveats=['This is reference measurement calibration, not PaD predictive accuracy.',
            'Independent known truth is a synthetic reciprocal-response matrix, not a proof of a causal network mechanism.',
            'Calibration uses the already-revealed Control WT and coverage metadata; this is development simulation, not new external evidence.',
            'Cell-level replication is synthetic; it does not supply missing biological replicate variance.',
            'Ten families per scenario give broad uncertainty for low familywise error rates; zero errors cannot certify 5% FWER.',
            'Borrowed zero-WT latent marginals are masked in empirical scenarios and do not reconstruct real missing-gene expression.'],
        old_real_trial_unchanged=True,model_predictions_read=False,model_fitting_performed=False)
    verify()
    (results/'simulation_summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    event(event='completed',engineering_acceptance=accepted,original_real_seal_unchanged=True)
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':main()
