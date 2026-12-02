"""Score pair-grouped predictions against the measured late parental fit in each target culture."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ('ford2023', 'fong2024', 'sun2020_quiescence', 'chymera2020')
KEY = ['gene_a', 'gene_b']
INDEX = KEY + ['source', 'target']
ENDS = ['Gal15', 'Anti15']
SEED = 20261130
END_NAMES = {
    'ford2023': ('Hs578T d28','MDA-MB-468 d28'),
    'fong2024': ('MCF7 d9','MDA-MB-231 d9'),
    'sun2020_quiescence': ('nitrogen restriction, h348','phosphorus restriction, h348'),
    'chymera2020': ('HAP1 untreated d18','HAP1 Torin1 d18'),
}

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load_reference(data, fold):
    meta = json.loads((data/'metadata.json').read_text())
    cycles = sorted(tuple(pair) for pair in meta['cycles'])
    sources, targets = map(list, zip(*cycles))
    assert len(sources) == len(set(sources)) == len(set(targets)) and set(sources) == set(targets)
    assert all(s != t for s,t in cycles)
    split = pd.read_csv(data/'folds.csv')
    ids = split.loc[split.fold.eq(fold), KEY].sort_values(KEY).reset_index(drop=True)
    assert not ids.duplicated().any() and ids.gene_a.lt(ids.gene_b).all()
    labels = data/('late_reserve.csv.gz' if fold == 0 else 'late_screen.csv.gz')
    late = pd.read_csv(labels)
    truth = []
    idx = pd.MultiIndex.from_frame(ids)
    for target in targets:
        sample = late.loc[late.batch.eq(target)].set_index(KEY)
        assert sample.index.is_unique and sample.index.sort_values().equals(idx)
        sample = sample.loc[idx]
        tt = []
        for end in ENDS:
            a,b,ab = (sample[f'{end}_{col}'].to_numpy() for col in ('a','b','ab'))
            assert np.isfinite([a,b,ab]).all()
            # Nearest measured single. Factorization preserves the original sign convention.
            tt.append(np.sign((b-a)*((a+b)/2-ab)).astype('int8'))
        truth.append(np.stack(tt, axis=-1))
    truth = np.stack(truth, axis=1)   # gene pair x target replicate x endpoint
    expected = ids.merge(pd.DataFrame(cycles, columns=['source','target']), how='cross')
    return ids, expected, truth, cycles, labels

def read_models(paths, expected, selected, study, fold):
    model = {}
    logs = []
    idx = pd.MultiIndex.from_frame(expected)
    for file in paths:
        if not file.is_file():
            raise FileNotFoundError(file)
        logs.append(dict(path=str(file), sha256=digest(file)))
        df = pd.read_csv(file, keep_default_na=False)
        if 'study' in df and set(df.study) != {study}:
            raise ValueError(f'Mixed study in {file}')
        if 'fold' in df and set(df.fold) != {fold}:
            raise ValueError(f'Mixed fold in {file}')
        for name, batch in df[df.model.isin(selected)].groupby('model',sort=False):
            seen = batch.set_index(INDEX)
            if not seen.index.is_unique or not seen.index.sort_values().equals(idx):
                raise ValueError(f'{study} / {name}: incomplete or duplicated predictions in {file}')
            values = seen.loc[idx,ENDS].to_numpy(float)
            if not np.isfinite(values).all():
                raise ValueError(f'{study} / {name}: non-finite predictions in {file}')
            signs = np.sign(values).astype('int8')
            if name in model and not np.array_equal(model[name], signs):
                raise ValueError(f'{study}: files disagree about model {name}')
            model[name] = signs
    missing = set(selected)-set(model)
    if missing:
        raise ValueError(f'{study}: no predictions for {sorted(missing)}')
    return model, logs

def utility(c,b):
    return {
        'n':c.size,'candidate_correct':int(c.sum()),'reference_correct':int(b.sum()),
        'repaired':int((c&~b).sum()),'broken':int((~c&b).sum()),
        'retained':int((c&b).sum()),'wrong_both':int((~c&~b).sum()),
        'net':int(c.sum())-int(b.sum()),
        'delta_pp':100.*(c.sum()-b.sum())/c.size if c.size else np.nan,
    }

def add_intervals(ids, weightspec, metrics, draws):
    """Draw shared genes once per panel; use identical weights for every model contrast."""
    scope_keys = list(weightspec)
    masks = np.column_stack([weightspec[s][0] for s in scope_keys])
    effects = np.column_stack([v['by_pair_delta'] for v in metrics])
    den_idx = [scope_keys.index(r['scope']) for r in metrics]
    records_per_pair = np.asarray([r['records_per_pair'] for r in metrics])
    genes,index = np.unique(ids.to_numpy(), return_inverse=True)
    a,b=index.reshape(-1,2).T
    rng=np.random.default_rng(SEED)
    probs=np.full(len(genes), 1./len(genes))
    sims=[]
    for start in range(0,draws,100):
        nodes = rng.multinomial(len(genes),probs,size=min(100,draws-start))
        w = (nodes[:,a]*nodes[:,b]).astype(float)
        den = (w@masks)[:,den_idx]*records_per_pair
        values = np.full(den.shape, np.nan)
        np.divide(100.*(w@effects),den,out=values,where=den>0)
        sims.append(values)
    samples = np.vstack(sims) if draws else np.empty((0,len(metrics)))
    for j,r in enumerate(metrics):
        s=samples[np.isfinite(samples[:,j]),j]
        r['low_pp'],r['high_pp']=np.quantile(s,[.025,.975]) if len(s) else (np.nan,np.nan)
        r.update(draws=draws, zero_weight=draws-len(s))
        del r['by_pair_delta'],r['records_per_pair']

def pair_names(ids, signs):
    genes_a=ids.gene_a.to_numpy()[:,None,None]
    genes_b=ids.gene_b.to_numpy()[:,None,None]
    return np.where(signs>0,genes_a,np.where(signs<0,genes_b,'tie'))

def study_score(study,data,predirs,contrasts,fold,draws,ledger):
    ids,expected,y,cycles,labels=load_reference(data,fold)
    p=len(ids)
    k=len(cycles)
    default_file = data/'out'/('confirm_predictions.csv.gz' if fold == 0 else 'screen_predictions.csv.gz')
    sealfile = data/'out'/('confirm_seal.json' if fold == 0 else 'screen_seal.json')
    if digest(default_file)!=json.loads(sealfile.read_text())['prediction_sha256']:
        raise ValueError(f'{study}: original score seal mismatch')
    paths=[default_file]+[root/study/f'predictions_{fold}.csv.gz' for root in predirs]
    selected=set(m for contrast in contrasts for m in contrast)
    signed,logs=read_models(paths,expected,selected,study,fold)
    predictors={name:values.reshape(p,k,2) for name,values in signed.items()}
    valid=np.all(y!=0,axis=2)
    hit={name:valid&np.all(z==y,axis=2) for name,z in predictors.items()}
    unanimous=np.all(valid,axis=1)&np.all(y==y[:,[0]],axis=(1,2))
    switch=unanimous&(y[:,0,0]!=y[:,0,1])
    stable=unanimous&~switch
    scope={'all':np.ones(p,dtype=bool),'switch':switch,'stable':stable}
    weightspec={name:(mask,) for name,mask in scope.items()}
    stratum=np.select([switch,stable,~valid.all(axis=1)],['switch','stable','tie'],default='discordant')
    true_parents=pair_names(ids,y)
    parent_preds={m:pair_names(ids,x) for m,x in predictors.items()} if ledger!='none' else {}
    metrics=[]; bycycle=[]; entries=[]; summaries=[]
    for name,h in hit.items():
        for subset,mask in scope.items():
            summaries.append(dict(study=study,model=name,scope=subset,pairs=int(mask.sum()),records=int(mask.sum()*k),
                                  both=int(h[mask].sum()),correct_all_replicates=int(h[mask].all(axis=1).sum())))
    for m,ref in contrasts:
        candidate,reference = hit[m],hit[ref]
        unanimous_c,unanimous_b = candidate.all(axis=1),reference.all(axis=1)
        base=dict(study=study,candidate=m,reference=ref)
        for name,mask in scope.items():
            c,b=candidate[mask],reference[mask]
            for unit,aa,bb,nrep in [('record',c,b,k),('all_replicates_pair',unanimous_c[mask],unanimous_b[mask],1)]:
                diff=aa.astype(float)-bb.astype(float)
                diff_pair=np.zeros(p)
                diff_pair[mask]=diff.reshape(len(diff),nrep).sum(axis=1)
                metrics.append(dict(**base,scope=name,unit=unit,**utility(aa,bb),records_per_pair=nrep,by_pair_delta=diff_pair))
            for j,(source,target) in enumerate(cycles):
                bycycle.append(dict(**base,scope=name,source=source,target=target,**utility(c[:,j],b[:,j])))
        if ledger!='none':
            keep=switch if ledger=='switch' else np.ones(p, bool)
            tab=ids.loc[keep].copy()
            tab.insert(0,'study',study)
            tab['candidate']=m;tab['reference']=ref;tab['stratum']=stratum[keep]
            tab['change']=np.select([unanimous_c[keep]&~unanimous_b[keep],~unanimous_c[keep]&unanimous_b[keep],unanimous_c[keep]&unanimous_b[keep]],
                                    ['repaired','broken','retained'],default='wrong_both')
            for j,(_,target) in enumerate(cycles):
                for h in [0,1]:
                    tab[f'target{target}_end{h+1}_true']=true_parents[keep,j,h]
                    tab[f'target{target}_end{h+1}_candidate']=parent_preds[m][keep,j,h]
                    tab[f'target{target}_end{h+1}_reference']=parent_preds[ref][keep,j,h]
                tab[f'target{target}_candidate_both']=candidate[keep,j]
                tab[f'target{target}_reference_both']=reference[keep,j]
            entries.append(tab)
    add_intervals(ids,weightspec,metrics,draws)
    return list(map(pd.DataFrame,[metrics,bycycle,summaries])),entries,dict(truth_file=str(labels),truth_sha256=digest(labels),endpoint_names=END_NAMES[study],predictions=logs)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=ROOT/'next9_score')
    parser.add_argument('--pred',type=Path,action='append',default=[],help='additional directory containing STUDY/predictions_0.csv.gz')
    parser.add_argument('--study',action='append',choices=STUDIES,help='defaults to all four opened studies')
    parser.add_argument('--contrast',action='append',help='candidate:comparator, repeat as needed')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--fold',type=int,choices=(0,1),default=0)
    parser.add_argument('--draws',type=int,default=5000)
    parser.add_argument('--ledger',choices=('none','switch','all'),default='switch')
    a=parser.parse_args()
    contrasts=[tuple(v.split(':',1)) for v in a.contrast] if a.contrast else [('fix_A','strongest_simple')]
    if any(len(z)!=2 or z[0]==z[1] for z in contrasts) or a.draws<0:
        parser.error('a contrast must be distinct candidate:comparator; number of draws nonnegative')
    a.out.mkdir(parents=True,exist_ok=True)
    metrics=[];bycycle=[];counts=[];led=[];audit={}
    for study in a.study or STUDIES:
        (m,b,c),records,receipt=study_score(study,a.data/study,a.pred,contrasts,a.fold,a.draws,a.ledger)
        metrics.append(m);bycycle.append(b);counts.append(c);led+=records;audit[study]=receipt
    for parts,name in [(metrics,'paired.csv'),(bycycle,'cycles.csv'),(counts,'methods.csv')]:
        pd.concat(parts,ignore_index=True).to_csv(a.out/name,index=False)
    panel_rows = []
    all_metrics = pd.concat(metrics, ignore_index=True)
    for key, g in all_metrics.groupby(['study','candidate','reference'],sort=False):
        row = dict(zip(['study','candidate','reference'],key))
        for tag,scope,unit in [('overall','all','record'),('switch','switch','all_replicates_pair'),('stable','stable','all_replicates_pair')]:
            item = g[g.scope.eq(scope)&g.unit.eq(unit)].iloc[0]
            row.update({tag+'_'+col:item[col] for col in ['n','candidate_correct','reference_correct','repaired','broken','retained','net','delta_pp','low_pp','high_pp']})
        row['overall_and_switch_goal'] = bool(row['overall_low_pp']>0 and row['switch_net']>0)
        row['stable_nondecreasing'] = bool(row['stable_net']>=0)
        panel_rows.append(row)
    pd.DataFrame(panel_rows).to_csv(a.out/'scorecard.csv',index=False)
    if led:
        pd.concat(led,ignore_index=True).to_csv(a.out/'relations.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    (a.out/'receipt.json').write_text(json.dumps(audit,indent=2)+'\n')

if __name__=='__main__':
    main()
