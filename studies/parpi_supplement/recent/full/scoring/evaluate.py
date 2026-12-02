"""Independently score sealed gate decisions using the unchanged held-out rho measurements."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits

TASK = ['scope','source_year','target_year','input_rep']
SLOT = TASK + ['anchor_id']
CANDIDATE = SLOT + ['partner_id']
DATA = ['partner_id','partner','rho1','rho2','rank1','rank2','hit1','hit2','hit','exact','scoring_rho']
DRAWS = 10000
SEED = 284018


def archive_read(z,name):
    with z.open('jipm_top3/'+name) as f:
        return pd.read_csv(f,compression='gzip' if name.endswith('.gz') else None,
                           float_precision='round_trip')


def validate_base(selected,arch,full_ledger):
    keys = CANDIDATE
    actual = selected[keys+['rank1','rank2','hit','exact']]
    old = arch[keys+['rank1','rank2','hit','exact']]
    audited = actual.merge(old,on=keys,how='outer',indicator=True,suffixes=('_new','_archive'),validate='one_to_one')
    assert len(audited)==1756 and audited._merge.eq('both').all()
    for c in ('rank1','rank2','hit','exact'):
        assert audited[c+'_new'].equals(audited[c+'_archive']), f'Prior {full_ledger} comparison mismatch in {c}'


def reference_pool(panel_path, scores_path, prior_path):
    with ZipFile(panel_path) as z:
        f=pd.concat([archive_read(z,f'inputs/features_{y}.csv.gz') for y in (2022,2023)],ignore_index=True)
        y=pd.concat([archive_read(z,f'inputs/truth_{y}.csv.gz') for y in (2022,2023)],ignore_index=True)
        old=archive_read(z,'results/scored_nominations.csv.gz')
    assert not f.duplicated(['batch','input_rep','anchor_id','partner_id']).any()
    assert not y.duplicated(['batch','pair_id']).any()
    within=f.rename(columns={'batch':'source_year'}).assign(scope='within')
    within['target_year']=within.source_year
    common=within.groupby(['anchor_id','partner_id']).source_year.transform('size').eq(4)
    cross=within.loc[common].groupby(['source_year','anchor_id','anchor','partner_id','partner','pair_id'],as_index=False)[['single','full']].mean()
    cross['scope']='cross';cross['input_rep']=0;cross['target_year']=4045-cross.source_year
    pool=pd.concat([within,cross],ignore_index=True)
    pool['pool_size']=pool.groupby(SLOT).partner_id.transform('size')
    pool=pool.loc[pool.pool_size.ge(10)]
    pool=pool.merge(y.rename(columns={'batch':'target_year'}),on=['target_year','pair_id'],how='left',validate='many_to_one')
    assert len(pool)==75682 and np.isfinite(pool[['rho1','rho2','single','full']]).all().all()
    pool=pool.sort_values(CANDIDATE).reset_index(drop=True)
    g=pool.groupby(SLOT,sort=False)
    crit=(pool.pool_size+9)//10
    for col in ['single','full']:
        pool[col+'_rank']=g[col].rank(method='first').astype(int)
    for i in (1,2):
        pool[f'rank{i}']=g[f'rho{i}'].rank(method='first').astype(int)
        pool[f'hit{i}']=pool[f'rho{i}'].lt(0)&pool[f'rank{i}'].le(crit)
        pool[f'exact{i}']=pool[f'rho{i}'].lt(0)&pool[f'rank{i}'].eq(1)
    cross=pool.scope.eq('cross');r1=pool.input_rep.eq(1)
    for c in ('hit','exact'):
        pool[c]=np.where(cross,pool[c+'1']&pool[c+'2'],np.where(r1,pool[c+'2'],pool[c+'1']))
    pool['scoring_rho']=np.where(cross,(pool.rho1+pool.rho2)/2,np.where(r1,pool.rho2,pool.rho1))
    pool['shortlisted']=pool.single_rank.le(3)|pool.full_rank.le(3)
    pool['rank_sum']=pool.single_rank+pool.full_rank
    base_scores=pd.read_csv(scores_path,usecols=['scope','source_year','input_rep','anchor_id','partner_id','base_rank','base_sumrank'])
    s_key=['scope','source_year','input_rep','anchor_id','partner_id']
    pool=pool.merge(base_scores,on=s_key,validate='one_to_one',how='left')
    assert not pool.base_rank.isna().any()
    def first(table,cost):
        return table.sort_values(SLOT+cost+['partner_id']).drop_duplicates(SLOT)
    eq=first(pool,['rank_sum','full_rank'])
    single=first(pool,['single_rank'])
    base=first(pool.loc[pool.shortlisted],['base_rank','base_sumrank','full_rank'])
    pri=pd.read_csv(prior_path)
    validate_base(eq,old[old.method.eq('equal')],'equal')
    validate_base(single,old[old.method.eq('single')],'single')
    validate_base(base,pri[pri.method.eq('base_training_prior')],'base')
    return pool, {'equal':eq,'single':single,'base':base}


REFS = ('equal', 'single', 'base')
QUANTILES = [.025, .975]


def load_frozen(paths, labels):
    if labels and len(labels) != len(paths):
        raise ValueError('Pass one method label per file or rely on its method column.')
    tables = []
    for pos, path in enumerate(paths):
        df = pd.read_csv(path, float_precision='round_trip')
        if labels:
            if 'method' in df and df.method.nunique() > 1:
                raise ValueError('Cannot replace distinct method names in one file.')
            df['method'] = labels[pos]
        if 'method' not in df or df.method.isna().any():
            raise ValueError('Frozen nominations need a method name for every row.')
        if not set(CANDIDATE).issubset(df.columns):
            raise ValueError('Frozen nominations missing slot or partner keys.')
        tables.append(df)
    new = pd.concat(tables, ignore_index=True)
    if new.duplicated(['method'] + SLOT).any():
        raise ValueError('Expected exactly one fixed nomination per method and slot.')
    return new


def indexed_pool(pool, refs):
    view = pool[SLOT + ['anchor', 'pool_size']].drop_duplicates(SLOT)
    for ref, data in refs.items():
        view = view.merge(data[SLOT + DATA + ['shortlisted']].rename(columns={
            c: ref+'_'+c for c in DATA+['shortlisted']}), on=SLOT, validate='one_to_one')
    short = pool.loc[pool.shortlisted].copy()
    def best(frame, prefix):
        return frame.groupby(SLOT)[['hit','exact']].any().rename(columns=lambda x: prefix+x)
    view = view.join(best(short,'shortlist_'),on=SLOT).join(best(pool,'whole_pool_'),on=SLOT)
    winners = short.loc[short.exact,SLOT+['partner_id','partner','rho1','rho2','rank1','rank2']]
    assert not winners.duplicated(SLOT).any()
    view = view.merge(winners.rename(columns=lambda x: ('shortlist_best_'+x) if x not in SLOT else x),
                      on=SLOT,how='left',validate='one_to_one')
    view['two_offer_exact'] = (view.equal_shortlisted & view.equal_exact) | view.base_exact
    view['two_offer_hit'] = (view.equal_shortlisted & view.equal_hit) | view.base_hit
    w = view.scope.eq('within')
    view['original_188'] = w & ~view.base_exact & view.shortlist_exact
    view['original_153'] = view.original_188 & ~view.two_offer_exact
    assert view.original_188.sum() == 188 and view.original_153.sum() == 153
    assert view.loc[w,'base_exact'].sum() == 908 and view.loc[w,'shortlist_exact'].sum() == 1096
    assert view.base_shortlisted.all() and view.single_shortlisted.all()
    return view, short


def score_method(nominations,view,short):
    fields = CANDIDATE + DATA[1:] + ['single_rank','full_rank','base_rank']
    selected = nominations[CANDIDATE].merge(short[fields],on=CANDIDATE,how='left',validate='one_to_one')
    if selected.hit.isna().any() or len(selected)!=len(view) or len(selected)!=1756:
        raise ValueError('Require one member of the fixed shortlist in every original slot.')
    table = view.merge(selected.rename(columns=lambda x:x if x in SLOT else 'selected_'+x),
                       on=SLOT,how='left',validate='one_to_one')
    if table.selected_hit.isna().any():
        raise ValueError('A frozen slot was missing.')
    table.insert(0,'method',nominations.method.iloc[0])
    table['selected_outside_EB'] = (table.selected_partner_id.ne(table.equal_partner_id) &
                                    table.selected_partner_id.ne(table.base_partner_id))
    table['repaired_188'] = table.original_188 & table.selected_exact
    table['repaired_153'] = table.original_153 & table.selected_exact
    table['loss_from_908'] = table.scope.eq('within') & table.base_exact & ~table.selected_exact
    table['retained_from_908'] = table.scope.eq('within') & table.base_exact & table.selected_exact
    for ref in REFS:
        table['changed_vs_'+ref]=table.selected_partner_id.ne(table[ref+'_partner_id'])
        for endpoint in ['hit','exact']:
            diff=table['selected_'+endpoint].astype(int)-table[ref+'_'+endpoint].astype(int)
            table[endpoint+'_delta_vs_'+ref]=diff
            table[endpoint+'_state_vs_'+ref]=np.select([diff.gt(0),diff.lt(0),table['selected_'+endpoint]],
                    ['gain','loss','both_correct'],default='both_miss')
        for rho in ('scoring_rho','rho1','rho2'):
            table[rho+'_delta_vs_'+ref] = table['selected_'+rho]-table[ref+'_'+rho]
    within=table[table.scope.eq('within')]
    assert within.selected_exact.sum() == 908 + within.repaired_188.sum()-within.loss_from_908.sum()
    assert (table.selected_hit<=table.shortlist_hit).all()
    return table.sort_values(SLOT)


def split_summary(data):
    for (y,r),df in data.groupby(['source_year','input_rep']):
        yield f'{y}_R{r}',df
    yield 'all_slots',data


def interval(draws):
    lo,hi = np.quantile(draws,QUANTILES)
    return {'low':float(lo),'high':float(hi)}


def paired_results(table):
    summary=[]; sens=[]; cross_int=[]; opportunities=[]
    for (method,scope),frame in table.groupby(['method','scope']):
        for ref in REFS:
            for task,df in split_summary(frame):
                row=dict(method=method,scope=scope,reference=ref,task=task,n=len(df),
                         changed=int(df['changed_vs_'+ref].sum()),selected_outside_EB=int(df.selected_outside_EB.sum()))
                for ep in ('hit','exact'):
                    s=df['selected_'+ep]; b=df[ref+'_'+ep]; delta=df[ep+'_delta_vs_'+ref]
                    gain=int(delta.gt(0).sum());loss=int(delta.lt(0).sum())
                    row.update({ep+'_selected':int(s.sum()),ep+'_reference':int(b.sum()),ep+'_gains':gain,
                        ep+'_losses':loss,ep+'_net':gain-loss,ep+'_net_pp':100*(gain-loss)/len(df),
                        ep+'_both':int((s&b).sum()),ep+'_neither':int((~s&~b).sum()),
                        ep+'_one_sided_exact_p_descriptive':float(binomtest(gain,gain+loss,alternative='greater').pvalue) if gain+loss else 1.0})
                row['mean_rho_selected']=df.selected_scoring_rho.mean()
                row['mean_rho_reference']=df[ref+'_scoring_rho'].mean()
                row['mean_delta_rho']=df['scoring_rho_delta_vs_'+ref].mean()
                summary.append(row)
            for ep,col,scale in [('hit','hit_delta_vs_',100),('exact','exact_delta_vs_',100),('rho','scoring_rho_delta_vs_',1)]:
                matrix=frame.pivot(index='anchor',columns=['source_year','input_rep'],values=col+ref).sort_index()
                weights=np.random.default_rng(SEED).exponential(size=(DRAWS,len(matrix)))
                v=scale*(weights@matrix.fillna(0).to_numpy())/(weights@matrix.notna().to_numpy(float))
                point=scale*matrix.mean(axis=0).to_numpy()
                for i,(y,r) in enumerate(matrix.columns):
                    sens.append(dict(method=method,scope=scope,reference=ref,metric=ep,task=f'{y}_R{r}',estimate=point[i],**interval(v[:,i])))
                sens.append(dict(method=method,scope=scope,reference=ref,metric=ep,task='equal_task_mean',estimate=point.mean(),**interval(v.mean(1))))
                if scope=='cross' and ep in ('hit','exact'):
                    assert matrix.shape==(291,2) and matrix.notna().all().all()
                    cross_int.append(dict(method=method,reference=ref,metric=ep,anchor_count=len(matrix),
                        net_2022_to_2023=int(matrix.iloc[:,0].sum()),net_2023_to_2022=int(matrix.iloc[:,1].sum()),
                        positive_both=bool((point>0).all()),min_direction_pp=float(point.min()),**interval(v.min(axis=1)),
                        shared_reweight_fraction_positive_both=float((v>0).all(1).mean()),
                        both_improve_same_anchor=int(matrix.gt(0).all(axis=1).sum()),
                        both_worsen_same_anchor=int(matrix.lt(0).all(axis=1).sum())))
        if scope=='within':
            for task, df in split_summary(frame):
                opportunities.append(dict(method=method,task=task,n=len(df),base_exact=int(df.base_exact.sum()),
                    selected_exact=int(df.selected_exact.sum()),shortlist_exact=int(df.shortlist_exact.sum()),
                    opportunity_188=int(df.original_188.sum()),repaired_188=int(df.repaired_188.sum()),
                    opportunity_153=int(df.original_153.sum()),repaired_153=int(df.repaired_153.sum()),
                    from_two_offer_remaining_35=int((df.repaired_188&~df.original_153).sum()),
                    original_908_retained=int(df.retained_from_908.sum()),original_908_lost=int(df.loss_from_908.sum())))
    return [pd.DataFrame(x) for x in (summary,sens,cross_int,opportunities)]


def frontier(view):
    data=[]
    for scope,f in view.groupby('scope'):
        for task,d in split_summary(f):
            for ep in ('hit','exact'):
                eq=d['equal_'+ep]; a=d['shortlist_'+ep]; pre=d['two_offer_'+ep]
                data.append(dict(scope=scope,task=task,metric=ep,n=len(d),equal=int(eq.sum()),single=int(d['single_'+ep].sum()),
                    base=int(d['base_'+ep].sum()),two_offer_cover=int(pre.sum()),shortlist_ceiling=int(a.sum()),
                    whole_pool_ceiling=int(d['whole_pool_'+ep].sum()),
                    equal_misses_reachable=int((~eq&a).sum()),equal_correct_unreachable_if_restricted=int((eq&~a).sum()),
                    max_net_vs_equal_with_shortlist=int(a.sum()-eq.sum()),remaining_beyond_EB=int((a&~pre).sum())))
    return pd.DataFrame(data)


def save_gzip(frame,path):
    frame.to_csv(path,index=False,compression={'method':'gzip','compresslevel':5,'mtime':0})


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args):
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    pool,refs=reference_pool(args.panel,args.base_scores,args.base_archive)
    view,short=indexed_pool(pool,refs); methods=load_frozen(args.methods,args.method_label)
    score=pd.concat([score_method(df,view,short) for _,df in methods.groupby('method',sort=True)],ignore_index=True)
    for name,df in zip(('paired_summary','anchor_sensitivity','cross_intersection','within_188_summary'),paired_results(score)):
        df.to_csv(out/(name+'.csv'),index=False)
    frontier(view).to_csv(out/'shortlist_ceiling.csv',index=False)
    save_gzip(score,out/'all_scored_slots.csv.gz')
    changed=score[['changed_vs_'+r for r in REFS]].any(axis=1)
    for scope in ('cross','within'):
        save_gzip(score.loc[changed&score.scope.eq(scope)],out/(scope+'_changed.csv.gz'))
    save_gzip(score.loc[score.original_188],out/'within_188_opportunities.csv.gz')
    save_gzip(score.loc[score.loss_from_908],out/'within_losses_from_908.csv.gz')
    evidence=short[CANDIDATE+['anchor','partner','pool_size','pair_id','single_rank','full_rank','base_rank','rank_sum',
                    'rho1','rho2','scoring_rho','rank1','rank2','hit1','hit2','hit','exact1','exact2','exact']].copy()
    evidence=evidence.merge(view[SLOT+['equal_partner_id','single_partner_id','base_partner_id','original_188','original_153']],
        on=SLOT,validate='many_to_one')
    for ref in REFS:
        evidence['selected_'+ref]=evidence.partner_id.eq(evidence[ref+'_partner_id'])
    for name,d in methods.groupby('method'):
        flag=evidence[CANDIDATE].merge(d[CANDIDATE].assign(selected=True),on=CANDIDATE,how='left',validate='one_to_one')
        evidence['selected__'+str(name)]=flag.selected.eq(True).to_numpy()
    save_gzip(evidence.sort_values(CANDIDATE),out/'shortlist_candidate_evidence.csv.gz')
    receipt=dict(inputs={str(p.name):digest(p) for p in (args.panel,args.base_scores,args.base_archive,*args.methods)},
          methods=sorted(methods.method.unique()),slots_per_method={'cross':582,'within':1174},pool_rows=len(pool),shortlist_rows=len(short),
          endpoint='cross hit means both target repeats strictly negative and top ceil(n/10); within hit and exact use the opposite repeat.',
          rho_delta='selected minus reference; more negative is stronger',bootstrap={'kind':'positive exponential fixed-anchor sensitivity',
          'draws':DRAWS,'seed':SEED,'same_weights_across_direction':True},
          checks=['Original single, equal and base chosen IDs, ranks and outcomes match archives for every slot.',
                  'One member of frozen top-3 union per method and slot. Original 188 opportunities including 153 outside E/B; 908 exact base.',
                  'Held-out 2-arm target outcomes used only after nomination freeze.'])
    (out/'score_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for opt in ('panel','base-scores','base-archive','out'):
        p.add_argument('--'+opt,type=Path,required=True)
    p.add_argument('--methods',type=Path,nargs='+',required=True)
    p.add_argument('--method-label',nargs='+')
    with threadpool_limits(limits=1):
        run(p.parse_args())
