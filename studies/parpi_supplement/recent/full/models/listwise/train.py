"""Fit an outcome-isolated source-year conditional choice model."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ID = ['anchor_id','anchor','partner_id','partner','pair_id']
SLOT = ['input_rep','anchor_id']
TASK = ['scope','source_year','target_year','input_rep']
COLS = ['rf','rs','rb','rpool','rworst_f','rworst_s','gap_f','gap_s','gap_b','spread_b','spread_f','spread_s']
RIDGES = (0.5,0.05)
INF = float('inf')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gene_fold(g):
    return int(hashlib.sha256(g.encode()).hexdigest(),16)%5


def load_input(folder,year):
    df = pd.read_csv(folder/f'candidates_{year}.csv.gz',float_precision='round_trip')
    assert df.source_year.eq(year).all() and not set(['rho1','rho2','strict','exact'])&set(df)
    within = df[df.scope=='within'].copy()
    cross = df[df.scope=='cross'].copy()
    # Open the two feature replicates only for the permissible cross-year view.
    for i in [1,2]:
        orig = within[within.input_rep==i][['anchor_id','partner_id','full','single']]
        cross=cross.merge(orig.rename(columns={'full':f'full_r{i}','single':f'single_r{i}'}),on=['anchor_id','partner_id'],validate='one_to_one')
        for c in ['full','single']:
            within[f'{c}_r{i}']=within[c]
    result=pd.concat([cross,within],ignore_index=True)
    result['ag']=result.anchor_id.map(gene_fold)
    result['pg']=result.partner_id.map(gene_fold)
    assert not result.duplicated(['scope',*SLOT,'partner_id']).any()
    return result


def panel(source,exclusions=()):
    x=source.loc[~source.ag.isin(exclusions)&~source.pg.isin(exclusions)].copy()
    x=x.sort_values([*SLOT,'partner_id']).reset_index(drop=True)
    n=x.groupby(SLOT).partner_id.transform('size')
    x=x[n>=10].copy()
    x['n']=n.loc[x.index]
    group=x.groupby(SLOT,sort=False)
    def rank(c):
        return group[c].rank(method='first')
    def scale(col):
        a=group[col].transform('quantile',q=.75)-group[col].transform('quantile',q=.25)
        return a.where(a>1e-12)
    x['full_rank']=rank('full').astype(int)
    x['single_rank']=rank('single').astype(int)
    b1,b2=rank('base_full1'),rank('base_full2')
    x['worst_base']=np.maximum(b1,b2);x['sum_base']=b1+b2
    x['base_mean']=(x.base_full1+x.base_full2)/2
    x['pooled']=(x.base_pred1+x.base_pred2)/2
    x['rf']=np.log(x.full_rank);x['rs']=np.log(x.single_rank)
    x['rb']=np.log(x.worst_base);x['rpool']=np.log(rank('pooled'))
    for c,short in [('full','f'),('single','s')]:
        x['rworst_'+short]=np.log(np.maximum(rank(c+'_r1'),rank(c+'_r2')))
        denom=scale(c)
        x['gap_'+short]=((x[c]-group[c].transform('min'))/denom).fillna(0).clip(upper=5)
        x['spread_'+short]=((x[c+'_r1']-x[c+'_r2']).abs()/denom).fillna(0).clip(upper=5)
    x['gap_b']=((x.base_mean-group.base_mean.transform('min'))/scale('base_mean')).fillna(0).clip(upper=5)
    x['spread_b']=((x.base_pred1-x.base_pred2).abs()/scale('pooled')).fillna(0).clip(upper=5)
    if 'rho1' in x:
        ncut=(x.n+9)//10
        h1=(x.rho1<0)&(rank('rho1')<=ncut)
        h2=(x.rho2<0)&(rank('rho2')<=ncut)
        x['strict']=np.where(x.input_rep.eq(0),h1&h2,np.where(x.input_rep.eq(1),h2,h1))
        x['exact']=np.where(x.input_rep.eq(1),(x.rho2<0)&rank('rho2').eq(1),(x.rho1<0)&rank('rho1').eq(1))
    x['rank_sum']=x.full_rank+x.single_rank
    x=x[x.full_rank.le(3)|x.single_rank.le(3)].copy()
    assert np.isfinite(x[COLS]).all().all()
    return x


def fit(x,task,lam):
    target='strict' if task=='cross' else 'exact'
    g=x.groupby(SLOT,sort=False)[target]
    positive=g.transform('sum')
    informative=positive.gt(0)&positive.lt(g.transform('size'))
    d=x.loc[informative].sort_values(SLOT+['partner_id'])
    prior=np.zeros(len(COLS))
    if task=='cross':
        prior[0:2]=1.
    else:
        prior[2]=2.
    if d.empty:
        return prior,0
    X=d[COLS].to_numpy()
    gid=d.groupby(SLOT,sort=False).ngroup().to_numpy()
    starts=np.r_[0,np.flatnonzero(np.diff(gid)!=0)+1]
    q=(d[target].astype(float)/d.groupby(SLOT)[target].transform('sum')).to_numpy()
    n=len(starts)
    def objective(beta):
        logits=-(X@beta)
        top=np.maximum.reduceat(logits,starts)
        e=np.exp(logits-top[gid])
        z=np.add.reduceat(e,starts)
        p=e/z[gid]
        penalty=beta-prior
        loss=(-q@logits+np.sum(top+np.log(z)))/n+.5*lam*(penalty@penalty)
        grad=(X.T @ (q-p))/n+lam*penalty
        return loss,grad
    result=minimize(objective,prior,jac=True,method='L-BFGS-B',bounds=[(0,None)]*len(prior),options={'ftol':1e-12,'gtol':1e-8,'maxiter':250})
    if not result.success:
        raise RuntimeError(result.message)
    return result.x,n


def costs(x,task,beta):
    d=x.copy()
    if beta is None:
        by=['rank_sum','full_rank','partner_id'] if task=='cross' else ['worst_base','sum_base','full_rank','partner_id']
        # Integer fallback ordinal compared within one shortlist, exact old tiebreak.
        d.sort_values(SLOT+by,inplace=True)
        d['cost']=d.groupby(SLOT,sort=False).cumcount().astype(float)
    else:
        d['cost']=d[COLS].to_numpy()@beta
        d.sort_values(SLOT+['cost','full_rank','partner_id'],inplace=True)
    d['choice_order']=d.groupby(SLOT,sort=False).cumcount()+1
    return d


def train_view(train,query,task,year):
    orig=panel(query)
    cache={}
    def source(ex):
        key=tuple(sorted(ex))
        if key not in cache:
            cache[key]=panel(train,key)
        return cache[key]
    def trained(d):
        return {lam:fit(d,task,lam) for lam in RIDGES}
    fitted={}
    def get(ex):
        key=tuple(sorted(ex))
        if key not in fitted:fitted[key]=trained(source(key))
        return fitted[key]
    picks=[]; audit=[]; trace=[]
    outcome='strict' if task=='cross' else 'exact'
    for outer in range(5):
        allow=source([outer])
        totals={k:[0,0] for k in (INF,*RIDGES)}
        for inner in sorted(set(range(5))-{outer}):
            val=allow[allow.ag.eq(inner)]
            models=get([inner,outer])
            for lam in totals:
                beta=None if np.isinf(lam) else models[lam][0]
                chosen=costs(val,task,beta).drop_duplicates(SLOT)
                out1=int(chosen[outcome].sum()); out2=int(chosen.strict.sum())
                totals[lam][0]+=out1;totals[lam][1]+=out2
                trace.append(dict(train_year=year,task=task,outer=outer,inner=inner,lam=lam,n=len(chosen),primary_hits=out1,strong_hits=out2))
        ok=[k for k in totals if task=='cross' or totals[k][1]>=totals[INF][1]]
        selected=max(ok,key=lambda k:(totals[k][0],k))
        if np.isinf(selected):
            beta=None;n_info=0
        else:
            beta,n_info=get([outer])[selected]
        case=orig[orig.ag.eq(outer)]
        ranked=costs(case,task,beta)
        ranked['outer']=outer;ranked['lam']=selected
        ranked['train_year']=year;ranked['method']='listwise'
        picks.append(ranked)
        audit.append(dict(train_year=year,task=task,outer=outer,lam=(selected if np.isfinite(selected) else "fallback"),informative_fit_slots=n_info,
              learned_coefficients=None if beta is None else dict(zip(COLS,beta.tolist())),inner_primary_gain_over_fallback=totals[selected][0]-totals[INF][0],inner_strong_gain=totals[selected][1]-totals[INF][1]))
    d=pd.concat(picks)
    d['score']=-d.cost
    return d[TASK+ID+['method','train_year','outer','lam','full_rank','single_rank','choice_order','score']],audit,trace


def run(args):
    source=args.source
    own=load_input(args.inputs,source);opp=load_input(args.inputs,4045-source)
    if args.truth.name!=f'truth_{source}.csv.gz':raise ValueError('Wrong truth file')
    t=pd.read_csv(args.truth,float_precision='round_trip')
    assert t.batch.eq(source).all() and t.pair_id.is_unique
    train=own.merge(t[['pair_id','rho1','rho2']],on='pair_id',how='left',validate='many_to_one')
    assert train[['rho1','rho2']].notna().all().all()
    outs=[];aud=[];tr=[]
    for task,q in [('cross',own),('within',opp)]:
        preds,sc,log=train_view(train[train.scope.eq(task)],q[q.scope.eq(task)],task,source)
        outs.append(preds);aud+=sc;tr+=log
    d=pd.concat(outs).sort_values(TASK+['anchor_id','choice_order'])
    top=d[d.choice_order.eq(1)]
    assert not top.duplicated(TASK+['anchor_id']).any()
    args.out.mkdir(exist_ok=True,parents=True)
    ranks=args.out/f'scores_{source}.csv.gz'
    d.to_csv(ranks,index=False,float_format='%.17g',compression={'method':'gzip','mtime':0})
    noms=args.out/f'nominations_{source}.csv'
    top.to_csv(noms,index=False,float_format='%.17g')
    pd.DataFrame(tr).to_csv(args.out/f'inner_{source}.csv',index=False)
    receipt=dict(source=source,outcome_filename=args.truth.name,outcome_sha256=sha(args.truth),code=sha(Path(__file__)),
        protocol=sha(args.protocol),data_sha256={p.name:sha(p) for p in map(lambda y:args.inputs/f'candidates_{y}.csv.gz',(2022,2023))},picks=sha(noms),ranks=sha(ranks),rows=len(top),models=aud)
    (args.out/f'seal_{source}.json').write_text(json.dumps(receipt,indent=2,allow_nan=False,default=str).replace('Infinity','"inf"')+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,required=True);p.add_argument('--truth',type=Path,required=True)
    p.add_argument('--source',type=int,choices=[2022,2023],required=True);p.add_argument('--protocol',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    run(p.parse_args())
