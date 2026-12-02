"""One locked Costanzo comparison: permit PaD to override matched addition on training evidence."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
PROTOCOL = '231fa90ed9d66cb78a28df82422a5834877c251468d68c72a40136d5f3ef8abe'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def genes(frame, ix):
    return set(frame.a.iloc[ix]) | set(frame.b.iloc[ix])


def fit_gate(engine, dest, mask_outer=None):
    assert sha(HERE/'protocol.json') == PROTOCOL
    sys.path.insert(0,str(engine/'src/pad'))
    import kernel
    from controls import Control
    from selection import select_from_inner
    modes = {'PaD':kernel.Data('Costanzo'),'A_match':Control('Costanzo','A_match')}
    data = modes['PaD']
    groups = data.groups
    if mask_outer is not None:
        for d in modes.values():
            d.y=d.y.astype(float,copy=True)
            d.y[groups[mask_outer]]=np.nan
    family_scores = {}
    source_files = [engine/'data/prepared/Costanzo.npz',engine/'data/prepared/Costanzo.csv']
    receipt = {'protocol_sha256':PROTOCOL,'prepared_files_sha256':{p.name:sha(p) for p in source_files},
               'outer_label_access':'only outside the held-out test group during fold-specific training/selection'}
    selectors = []
    for family,d in modes.items():
        assert d.n==657 and set(groups)=={'0','1','2','3','4'}
        # For five endpoint-disjoint groups there are few unique training sets.
        # Cache predictions keyed by the exact indices; the native fit reads
        # only labels at these indices.
        cache = {}
        def all_configs(ids):
            key=tuple(sorted(map(int,ids)))
            if key not in cache:
                assert np.all(np.isfinite(d.y[list(key)]))
                mat=[]
                for theta in kernel.WEIGHTS:
                    fits=kernel.fit(d,key,theta)
                    for lam in kernel.LAMBDAS:
                        direct,rev=fits[lam]
                        assert np.array_equal(direct,-rev)
                        mat.append(direct)
                cache[key]=np.stack(mat)
            return cache[key]
        for outer in groups:
            if mask_outer is not None and outer!=mask_outer:
                continue
            eligible = np.asarray(d.allowed[outer])
            outer_genes=genes(d.g,groups[outer])
            assert not (outer_genes & genes(d.g,eligible))
            scores=np.full(d.n,np.nan)
            for inner,group in groups.items():
                val=np.intersect1d(eligible,group)
                if not len(val):
                    continue
                tr=np.intersect1d(eligible,d.allowed[inner])
                held_genes=outer_genes | genes(d.g,val)
                assert not held_genes & genes(d.g,tr)
                # Nested selection: no inner-validation labels may select
                # hyperparameters for their own OOF prediction.
                train_preds=np.full((len(kernel.WEIGHTS)*len(kernel.LAMBDAS),d.n),np.nan)
                inner_inner_folds=[]
                for group_id,level3_group in groups.items():
                    validation=np.intersect1d(tr,level3_group)
                    if not len(validation):
                        continue
                    train3=np.intersect1d(tr,d.allowed[group_id])
                    assert not (held_genes | genes(d.g,validation)) & genes(d.g,train3)
                    train_preds[:,validation]=all_configs(train3)[:,validation]
                    inner_inner_folds.append(group_id)
                assert len(inner_inner_folds)==3 and np.isfinite(train_preds[:,tr]).all()
                cfg,*_=select_from_inner(d,tr,train_preds[:,tr])
                scores[val]=all_configs(tr)[cfg,val]
                selectors.append({'family':family,'outer':outer,'inner':inner,'selected_config':int(cfg),
                                  'weight_index':int(cfg//len(kernel.LAMBDAS)),
                                  'lambda':kernel.LAMBDAS[cfg%len(kernel.LAMBDAS)],'train_pairs':len(tr),
                                  'validation_pairs':len(val),'inner_tuning_groups':','.join(inner_inner_folds)})
            assert np.array_equal(np.flatnonzero(np.isfinite(scores)),eligible)
            assert not np.isfinite(scores[groups[outer]]).any()
            family_scores[outer,family]=scores
    rows=[]
    gates=[]
    for outer in groups:
        if mask_outer is not None and outer!=mask_outer:
            continue
        tr=data.allowed[outer]
        g=data.g.iloc[tr][['a','b','pair','fold']].copy()
        g.insert(0,'outer',int(outer))
        g['truth_positive']=data.y[tr]>0
        for family in modes:
            g[family]=family_scores[outer,family][tr]
            g[family+'_correct']=(g[family]>=0)==g.truth_positive
        g['gain']=g.PaD_correct & ~g.A_match_correct
        g['loss']=~g.PaD_correct & g.A_match_correct
        gain,loss=int(g.gain.sum()),int(g.loss.sum())
        gates.append({'outer':int(outer),'training_n':len(g),'inner_gains':gain,'inner_harms':loss,
                      'allow_pad':bool(gain>loss)})
        rows.append(g)
    allrows=pd.concat(rows,ignore_index=True)
    allrows.to_csv(dest/'inner_oof.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    pd.DataFrame(selectors).to_csv(dest/'inner_selection.csv',index=False)
    save(dest/'gates.json',gates)
    receipt.update({'trained_outer_folds':[x['outer'] for x in gates],
                    'inner_selections':len(selectors),'inner_oof_rows':len(allrows),
                    'outer_gate_sha256':sha(dest/'gates.json'),'inner_oof_sha256':sha(dest/'inner_oof.csv.gz')})
    save(dest/'gate_seal.json',receipt)


def score(engine, native, dest):
    gates={r['outer']:r for r in json.loads((dest/'gates.json').read_text())}
    seal=json.loads((dest/'gate_seal.json').read_text())
    assert seal['protocol_sha256']==PROTOCOL and sha(dest/'gates.json')==seal['outer_gate_sha256']
    frame=pd.read_csv(engine/'data/prepared/Costanzo.csv')[['fold','pair','a','b','target','single_fitness_missing']].copy()
    assert len(frame)==657 and frame.pair.is_unique and set(frame.fold)==set(gates)
    for family in ('PaD','A_match'):
        pred=pd.read_csv(native/f'{family}_predictions.csv')
        assert pred[['a','b','pair']].equals(frame[['a','b','pair']])
        np.testing.assert_array_equal(2*pred.target-1,frame.target)
        frame[family]=pred.direction
    frame['gate_open']=frame.fold.map({k:r['allow_pad'] for k,r in gates.items()})
    frame['gated']=np.where(frame.gate_open,frame.PaD,frame.A_match)
    for fam in ('PaD','A_match','gated'):
        frame[fam+'_ok']=(frame[fam]>=0)==(frame.target>0)
    frame['raw_beneficial']=frame.PaD_ok & ~frame.A_match_ok
    frame['raw_harmful']=frame.A_match_ok & ~frame.PaD_ok
    frame['rescued_vs_pad']=frame.gated_ok & ~frame.PaD_ok
    frame['lost_vs_pad']=~frame.gated_ok & frame.PaD_ok
    frame['new_vs_add']=frame.gated_ok & ~frame.A_match_ok
    frame['lost_vs_add']=~frame.gated_ok & frame.A_match_ok
    frame.to_csv(dest/'outer_pair_ledger.csv',index=False)
    counts=[]
    for fold,sub in frame.groupby('fold',sort=True):
        d=gates[fold].copy()
        d['outer_n']=len(sub)
        cols=['PaD_ok','A_match_ok','gated_ok','raw_beneficial','raw_harmful','rescued_vs_pad','lost_vs_pad','new_vs_add','lost_vs_add']
        d.update({a:int(sub[a].sum()) for a in cols})
        counts.append(d)
    pd.DataFrame(counts).to_csv(dest/'fold_counts.csv',index=False)
    summary={a:int(frame[a].sum()) for a in cols}
    for a in cols[3:]:
        summary[a+'_pairs']=frame.loc[frame[a],'pair'].to_list()
    summary.update({'n':len(frame),'gates_open':int(sum(g['allow_pad'] for g in gates.values())),
                    'gates_fallback':int(sum(not g['allow_pad'] for g in gates.values())),
                    'outer_margins_exact_additive':int(np.sum(frame.gated==frame.A_match)),
                    'outer_orientations_equal_additive':int(np.sum((frame.gated>=0)==(frame.A_match>=0))),
                    'strictly_nested_selector_count':seal['inner_selections'],
                    'reference_predictions':{f:sha(native/f'{f}_predictions.csv') for f in ('PaD','A_match')},
                    'gate_seal_sha256':sha(dest/'gate_seal.json')})
    save(dest/'result.json',summary)
    print(json.dumps(summary,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--engine',required=True,type=Path)
    p.add_argument('--native',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--mask-audit-fold',type=int)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    with threadpool_limits(1):
        fit_gate(a.engine.resolve(),a.out, None if a.mask_audit_fold is None else str(a.mask_audit_fold))
    if a.mask_audit_fold is None:
        score(a.engine,a.native,a.out)


if __name__=='__main__':
    main()
