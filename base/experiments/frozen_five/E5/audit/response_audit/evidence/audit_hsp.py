"""Read source workbooks and audit Hsp12 endpoints and interventions without fitting."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TASKS = ['rate','duration']
KEYS = ['a','b']
EPSILON = 1e-10


def check_sources(inputs, phenotypes, labels):
    src = json.loads((inputs/'source_manifest.json').read_text())
    ids = {x['file']:x['sha256'] for x in src['xlsx']}
    for name,key in [('2015_EV3.xlsx','2015-4.xlsx'),('2019_EV2.xlsx','2019-4.xlsx')]:
        assert hashlib.sha256((inputs/name).read_bytes()).hexdigest() == ids[key]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',UserWarning)
        ev2 = pd.read_excel(inputs/'2019_EV2.xlsx',sheet_name=None)
        ev3 = pd.read_excel(inputs/'2015_EV3.xlsx',sheet_name=['A - Hsp12-GFP data','E - Single mutants '])
    legend = ' '.join(ev2['Legend'].astype(str).values.flatten())
    assert '-1 - epistasis of mutant1' in legend and '1 - epistasis of mutant2' in legend
    signs=defaultdict(list)
    for ix,x in enumerate(ev2['Dataset EV2'].itertuples(index=False,name=None),2):
        left,right=str(x[0]).strip().upper(),str(x[1]).strip().upper()
        pair=tuple(sorted([left,right]))
        for t,label in zip(TASKS,[x[4],x[3]]):
            if label in (-1,1):
                signs[(pair,t)].append((left if label==-1 else right,ix,int(label)))
    single=ev3['E - Single mutants '].iloc[:,:2].set_index('Unnamed: 0').iloc[:,0]
    doubles=defaultdict(list)
    for ix,x in enumerate(ev3['A - Hsp12-GFP data'].itertuples(index=False,name=None),2):
        if pd.notna(x[2]) and x[2]>0:
            doubles[tuple(sorted(str(i).strip().upper() for i in x[:2]))].append((x[2],ix))
    rows=[]
    for ph in phenotypes.itertuples(index=False):
        name_key=tuple(sorted([ph.a_name,ph.b_name]))
        measurements=doubles[name_key]
        canonical=(ph.a,ph.b)
        assert ph.a < ph.b and ph.a_name!=ph.b_name
        assert ph.s_a_kcl==single[ph.a_name] and ph.s_b_kcl==single[ph.b_name]
        assert ph.d_kcl==np.median([v for v,_ in measurements])
        for t in TASKS:
            info=signs[(name_key,t)]
            parents={name for name,_,_ in info}
            target=labels.loc[canonical,t]
            if pd.isna(target):
                # Eligibility follows the locked historical table, including previous
                # sampling and quality filters. Additional EV2 calls cannot be inserted.
                continue
            assert len(parents)==1
            parent=next(iter(parents))
            assert parent==(ph.a_name if target==1 else ph.b_name)
            rows.append(dict(a=ph.a,b=ph.b,A=ph.a_name,B=ph.b_name,endpoint=t,
                             canonical_y=int(target),EV2_parent=parent,
                             EV2_rows='|'.join(str(r) for _,r,_ in info),
                             EV2_raw_signs='|'.join(str(s) for _,_,s in info),
                             static_A=ph.s_a_kcl,static_B=ph.s_b_kcl,static_AB=ph.d_kcl,
                             EV3_2015_double_rows='|'.join(str(r) for _,r in measurements)))
    return pd.DataFrame(rows)


def check_folds(blind, labels, dual, gene_names):
    cached=pd.read_csv(blind/'results/rebuilt/calibration.csv.gz')
    cached=cached[cached.model=='A'].set_index(KEYS)
    full_pairs=list(labels.index)
    scored_pairs=list(dual.index)
    row_counts=labels.notna().sum(axis=1).to_numpy()
    def eligibility(q):
        return np.array([set(q).isdisjoint(z) for z in full_pairs])
    allowed={c:eligibility(c) for c in scored_pairs}
    offs=[]; incidences=[]
    for outer in scored_pairs:
        outer_mask=allowed[outer]
        raw=cached.loc[[outer]].reset_index().set_index(['inner_a','inner_b'])
        eligible_inner=[i for i in scored_pairs if set(i).isdisjoint(outer)]
        assert not raw.index.has_duplicates and set(raw.index)==set(eligible_inner)
        inner_n=[]
        for inner in eligible_inner:
            assert set(inner).isdisjoint(outer)
            expected=int(row_counts[outer_mask & allowed[inner]].sum())
            v=raw.loc[inner]
            assert int(v.train_rows)==expected
            np.testing.assert_array_equal(v[['true_rate','true_duration']].to_numpy(int),
                                          dual.loc[inner,TASKS].to_numpy(int))
            inner_n.append(expected)
        offs.append(dict(a=outer[0],b=outer[1],train_pairs=int(outer_mask.sum()),
                         train_single_endpoint_rows=int(row_counts[outer_mask].sum()),
                         inner_dual_pairs=len(eligible_inner),min_inner_train_rows=min(inner_n),
                         max_inner_train_rows=max(inner_n),outer_gene_overlap=0,inner_gene_overlap=0))
    for gene in sorted(set(x for p in scored_pairs for x in p)):
        mask=[gene in p for p in scored_pairs]
        rows=dual.loc[mask]
        incidences.append(dict(orf=gene,gene=gene_names[gene],pairs=len(rows),
                               true_switch=int((rows.rate!=rows.duration).sum()),
                               stable=int((rows.rate==rows.duration).sum())))
    return pd.DataFrame(offs),pd.DataFrame(incidences)


def labels_for(scores):
    return np.where(abs(scores)<=EPSILON,0,np.sign(scores)).astype(int)


def model_ledger(name,orig,score):
    assert score.index.is_unique and set(score.index)==set(orig.index)
    score=score.loc[orig.index]
    out=orig.copy()
    out['model']=name
    for t in TASKS:
        out[t+'_score']=score[t+'_score']
        out[t+'_pred']=labels_for(out[t+'_score'])
    out['both_correct']=out.rate_pred.eq(out.rate) & out.duration_pred.eq(out.duration)
    out['change']=out.both_correct.astype(int)-out.ref_correct.astype(int)
    out['either_sign_changed']=out.rate_pred.ne(out.rate_ref) | out.duration_pred.ne(out.duration_ref)
    return out.reset_index()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,default=HERE.parent/'hsp_blind')
    p.add_argument('--candidate',type=Path,default=HERE.parent/'hsp_new/results/pair_predictions.csv')
    p.add_argument('--candidate-rate',default='rate_score')
    p.add_argument('--candidate-duration',default='duration_score')
    args=p.parse_args()
    inputs=HERE/'input'; dest=HERE/'results';dest.mkdir(exist_ok=True)
    data=args.base/'input'
    phen=pd.read_csv(data/'phenotypes.csv')
    records=pd.read_csv(data/'practice_labels.csv')
    lab=records.pivot(index=KEYS,columns='task',values='y').sort_index()[TASKS]
    dual=lab.dropna().astype(int)
    witnessed=check_sources(inputs,phen,lab)
    assert len(dual)==144 and len(lab)==320 and len(witnessed)==len(records)==464
    source=phen.set_index(KEYS).loc[dual.index,['a_name','b_name']].rename(columns={'a_name':'A','b_name':'B'})
    names=dict(zip(phen.a,phen.a_name))|dict(zip(phen.b,phen.b_name))
    folds,degrees=check_folds(args.base,lab,dual,names)
    with np.load(data/'expression.npz',allow_pickle=False) as arch:
        ids=pd.MultiIndex.from_arrays([arch['u'],arch['v']])
        assert set(ids)==set(lab.index) and ids.is_unique
        x=arch['xp'];xr=arch['xpr'];assert np.isfinite(x).all()
        swap_error=float(abs(xr-x*np.array([-1,1,1,1,1,1,1,1])).max())
        assert swap_error<1e-12
        features=[str(k) for k in arch['feature_names']]
        prior=json.loads((inputs/'preceding_264_expression_provenance.json').read_text())
        precursor=inputs/'preceding_264_expression.npz'
        assert hashlib.sha256(precursor.read_bytes()).hexdigest()==prior['expression_npz_sha256']
        np.testing.assert_allclose(arch['coefficients_raw'],prior['coefficients_raw'],atol=1e-14,rtol=0)
        with np.load(precursor,allow_pickle=False) as old:
            old_pairs=pd.MultiIndex.from_arrays([old['u'],old['v']]); ix=ids.get_indexer(old_pairs)
            assert len(ix)==264 and (ix>=0).all()
            for key in ['xp','xpr']:
                np.testing.assert_allclose(arch[key][ix],old[key],atol=1e-14,rtol=0)
    directly=witnessed.merge(dual.reset_index()[KEYS],on=KEYS)
    directly.to_csv(dest/'source_signs_288.csv',index=False)
    folds.to_csv(dest/'fold_isolation.csv',index=False)
    degrees.sort_values(['pairs','orf'],ascending=[False,True]).to_csv(dest/'gene_incidence.csv',index=False)
    base=pd.read_csv(data/'archived_baseline99.csv').set_index(KEYS).loc[dual.index]
    orig=source.join(dual);orig['is_switch']=orig.rate.ne(orig.duration)
    orig['rate_ref']=labels_for(base.rate_score);orig['duration_ref']=labels_for(base.duration_score)
    orig['ref_correct']=orig.rate_ref.eq(orig.rate)&orig.duration_ref.eq(orig.duration)
    assert (orig.ref_correct.sum(),sum(orig.is_switch&orig.ref_correct))==(99,5)
    all_ledger=[]
    neural=pd.read_csv(args.base/'results/neural_scores.csv')
    for seed,group in neural.groupby('seed'):
        all_ledger.append(model_ledger('seed_'+str(seed),orig,group.set_index(KEYS)))
    candidate_scores=neural.groupby(KEYS)[['rate_score','duration_score']].mean()
    all_ledger.append(model_ledger('three_seed_mean_margin',orig,candidate_scores))
    effects={}
    if args.candidate.exists():
        new=pd.read_csv(args.candidate).set_index(KEYS)
        aligned=new.loc[base.index]
        score_delta=(aligned[[args.candidate_rate,args.candidate_duration]].to_numpy()
                     -aligned[['baseline_rate','baseline_duration']].to_numpy())
        effects=dict(nonzero_beta=int(aligned.beta.ne(0).sum()),
                     outer_folds_admitting_nonzero=int(aligned.eligible_nonzero.gt(0).sum()),
                     max_abs_new_vs_own_base=float(np.abs(score_delta).max()),
                     max_base_change_vs_archive=float(np.abs(aligned[['baseline_rate','baseline_duration']].to_numpy()
                                                             -base[['rate_score','duration_score']].to_numpy()).max()))
        all_ledger.append(model_ledger('single_coefficient',orig,new[[args.candidate_rate,args.candidate_duration]].rename(
            columns={args.candidate_rate:'rate_score',args.candidate_duration:'duration_score'})))
    ledger=pd.concat(all_ledger,ignore_index=True)
    ledger.to_csv(dest/'all_pair_calls.csv',index=False)
    changed=ledger[ledger.change.ne(0)]
    changed.to_csv(dest/'repairs_losses_vs99.csv',index=False)
    def summarize(z):
        return pd.Series(dict(n=len(z),both_correct=int(z.both_correct.sum()),ref_correct=int(z.ref_correct.sum()),
                              repairs=int(z.change.eq(1).sum()),losses=int(z.change.eq(-1).sum()),
                              either_call_changed=int(z.either_sign_changed.sum())))
    summary=ledger.groupby(['model','is_switch']).apply(summarize,include_groups=False).reset_index()
    summary.to_csv(dest/'changes_summary.csv',index=False)
    repeats=pd.read_csv(inputs/'kinetic_replicate_proximity.csv')
    diff=(repeats.rep_value-repeats.single_B).abs()-(repeats.rep_value-repeats.single_A).abs()
    signed=np.where(diff.gt(1.e-9),1,np.where(diff.lt(-1.e-9),-1,0))
    np.testing.assert_array_equal(signed,repeats.sgn)
    observed=[]
    for (a,b,t),part in repeats.groupby(KEYS+['task']):
        part=part[np.isfinite(part.rep_value)]
        nonzero=part[part.sgn.isin([-1,1])]
        if len(nonzero)>=2 and len(nonzero)==len(part) and nonzero.sgn.nunique()==1:
            ev2=int(dual.loc[(a,b),t]);s=int(nonzero.sgn.iloc[0])
            observed.append(dict(a=a,b=b,endpoint=t,n_observed=len(part),proxy_parent_y=s,EV2_y=ev2,agrees=s==ev2))
    proxy=pd.DataFrame(observed)
    proxy.to_csv(dest/'kinetic_proxy_agreement.csv',index=False)
    result=dict(candidate_activation=effects,earlier_expression_264_agree=True,phenotypes_checked=len(phen),positive_static_values_verified=len(phen)*3,
                EV2_canonical_signs_checked=len(witnessed),dual=144,expression_sha256=hashlib.sha256((data/'expression.npz').read_bytes()).hexdigest(),
                expression_columns=features,max_swap_error=swap_error,
                n_genes=len(degrees),n_orientation_switch=int(orig.is_switch.sum()),n_shared_gene_edge_pairs=int((degrees.pairs*(degrees.pairs-1)/2).sum()),
                total_edge_pairs=int(len(orig)*(len(orig)-1)/2),verified_inner_held_pair_score_rows=int(folds.inner_dual_pairs.sum()),
                degree_min=int(degrees.pairs.min()),degree_max=int(degrees.pairs.max()),
                source_labels={'canonical_plus':'first ORF a','canonical_minus':'second ORF b',
                               'EV2_minus':'mutant 1','EV2_plus':'mutant 2'},
                EV3_replicate_support_agreement={k:{'clear':len(v),'equal_to_EV2':int(v.agrees.sum())} for k,v in proxy.groupby('endpoint')})
    conditional=HERE.parent/'hsp_conditional/results/raw_conditional_predictions.csv'
    if conditional.exists():
        raw=pd.read_csv(conditional)
        assert not set(raw.columns) & {'true_target','is_switch','true_switch','correct','rate_y','duration_y'}
        conditional_scores=[]
        for tar,part in raw.groupby('target'):
            assert tar in TASKS
            known=next(t for t in TASKS if t!=tar)
            chunk=part.set_index(KEYS)
            assert chunk.index.is_unique and set(chunk.index)==set(dual.index)
            assert chunk.known_endpoint.eq(known).all()
            np.testing.assert_array_equal(chunk.known_sign,dual.loc[chunk.index,known])
            assert chunk.known_sign.eq(chunk['copy']).all()
            signed=chunk.join(dual).sort_index()
            assert signed.conditional.eq(np.where(signed.p_agreement>=.5,signed.known_sign,-signed.known_sign)).all()
            for group,groupdf in [('both',signed),('switch',signed[signed.rate!=signed.duration]),('stable',signed[signed.rate==signed.duration])]:
                conditional_scores.append(dict(known=known,target=tar,group=group,n=len(groupdf),
                     **{col:int((groupdf[col]==groupdf[tar]).sum()) for col in ['copy','conditional','blind99']}))
        pd.DataFrame(conditional_scores).to_csv(dest/'conditional_scoring_check.csv',index=False)
    (dest/'source_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2));print(summary.to_string(index=False))

if __name__=='__main__':
    main()
