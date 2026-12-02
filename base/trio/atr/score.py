"""Score sealed common-entry ATR outer-fold predictions and audit archived PaD/additive metrics."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROW=['row_id','pair_id','hgnc_a','hgnc_b','gene_a','gene_b']
FOLD=['repeat','fold','input_rep','target_rep']
DIRECTIONS=[(1,2),(2,1)]
MODELS=['additive','PaD','pad_new']
SPLITS=2
DRAWS=2000
SEED=20261130
NPAIRS=15750
KEY=ROW+FOLD


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(source, fits):
    paths=[]
    for repeat in (0,1):
        for fold in range(5):
            split=f'r{repeat}_f{fold}'
            for inp,tar in DIRECTIONS:
                job=f'{split}_D{inp}_Y{tar}'
                folder=fits/job
                for file in ['receipt.json','predictions.csv.gz']:
                    if not (folder/file).is_file():
                        raise ValueError(f'Missing sealed fit {job}/{file}')
                paths.append((job,split,folder,repeat,fold,inp,tar))
    result=[];information=[]
    for job,split,folder,repeat,fold,inp,tar in paths:
        receipt=json.loads((folder/'receipt.json').read_text())
        assert receipt['job']==job and receipt['prediction_sha256']==sha(folder/'predictions.csv.gz')
        specpath=source/'protocol/splits'/f'{split}.json'
        spec=json.loads(specpath.read_text())
        assert receipt['split_sha256']==sha(specpath)
        new=pd.read_csv(folder/'predictions.csv.gz')
        assert len(new)==3150 and new.row_id.is_unique and set(new.row_id)==set(spec['outer_test'])
        assert set(spec['outer_test']).isdisjoint(spec['outer_train'])
        assert all(new[k].eq(v).all() for k,v in zip(FOLD,[repeat,fold,inp,tar]))
        arch=source/'results'/job/'outer_predictions.csv'
        old=pd.read_csv(arch,usecols=KEY+['model','prediction'])
        old=old[old.model.isin(['additive','PaD'])]
        wide=old.pivot(index=KEY,columns='model',values='prediction').reset_index()
        d=new.merge(wide,on=KEY,validate='one_to_one')
        assert len(d)==3150
        diff=float((d.PaD-d.pad_old_refitted).abs().max())
        assert diff<=1e-7 and receipt['max_error_old']<=1e-7
        info=dict(job=job,recipe=receipt['parent_penalty'],n_test=len(d),max_abs_old_refit_difference=diff,
                  new_sha256=receipt['prediction_sha256'],split_sha256=receipt['split_sha256'],
                  old_prediction_sha256=sha(arch))
        information.append(info)
        result.append(d)
    combined=pd.concat(result,ignore_index=True)
    targets=source/'data/all_targets_FOR_SCORING.csv'
    y=pd.read_csv(targets,usecols=ROW+['rep1_target','rep2_target'])
    d=combined.merge(y,on=ROW,how='inner',validate='many_to_one')
    assert len(d)==len(combined)==63000
    assert np.isfinite(d[MODELS+['pad_old_refitted','rep1_target','rep2_target']].to_numpy()).all()
    d['observed']=np.where(d.target_rep.eq(1),d.rep1_target,d.rep2_target)
    d.drop(columns=['rep1_target','rep2_target'],inplace=True)
    for m in MODELS:
        d[m+'_se']=(d[m]-d.observed)**2
    d['old_minus_new_se']=d.PaD_se-d.pad_new_se
    return d,information,sha(targets)


def cluster(values,keys):
    """Multinomial gene-node weights indexed in original HGNC identifier sort order."""
    ga,gb=keys.hgnc_a.to_numpy(str),keys.hgnc_b.to_numpy(str)
    genes,ids=np.unique(np.r_[ga,gb],return_inverse=True)
    a,b=np.split(ids,2)
    assert len(genes)==178 and (a!=b).all()
    rng=np.random.default_rng(SEED);out=[]
    for i in range(0,DRAWS,64):
        n=min(64,DRAWS-i)
        counts=rng.multinomial(len(genes),np.full(len(genes),1./len(genes)),size=n)
        w=counts[:,a].astype(float)*counts[:,b]
        den=w.sum(1)
        assert (den>0).all()
        out.append(w@values/den[:,None])
    return np.vstack(out)


def compute(d, published):
    keys=ROW+['input_rep','target_rep']
    both=d.groupby(keys,as_index=False).agg(n=('repeat','size'),observed=('observed','first'),
                  additive_se=('additive_se','mean'),PaD_se=('PaD_se','mean'),pad_new_se=('pad_new_se','mean'))
    assert both.n.eq(SPLITS).all() and len(both)==NPAIRS*2
    both['old_minus_new_se']=both.PaD_se-both.pad_new_se
    detail=d.pivot(index=keys,columns=['repeat'],values=['fold','PaD','pad_new','old_minus_new_se'])
    detail.columns=[f'{label}_repeat{repeat}' for label,repeat in detail.columns]
    both=both.merge(detail.reset_index(),on=keys,validate='one_to_one')
    for k in range(2):both['fold_repeat'+str(k)]=both['fold_repeat'+str(k)].astype(int)
    result=[]; top=[];mat=[];slices=[]
    for inp,tar in DIRECTIONS:
        one=both[both.input_rep.eq(inp)].sort_values('row_id').reset_index(drop=True)
        assert one.row_id.nunique()==NPAIRS
        if slices:
            assert slices[0][ROW].equals(one[ROW])
        mat.append(one[[m+'_se' for m in MODELS]].to_numpy())
        slices.append(one)
        for cat,ascending in [('improved',False),('worsened',True)]:
            rank=one.sort_values(['old_minus_new_se','pair_id'],ascending=[ascending,True]).head(12).copy()
            rank['change']=cat
            assert (rank.old_minus_new_se.gt(0) if cat=='improved' else rank.old_minus_new_se.lt(0)).all()
            rank['rank']=range(1,len(rank)+1)
            top.append(rank)
    bst=cluster(np.column_stack(mat),slices[0])
    for arm,(inp,tar) in enumerate(DIRECTIONS):
        one=slices[arm]
        block=bst[:,arm*len(MODELS):(arm+1)*len(MODELS)]
        for c,b in [('PaD','additive'),('pad_new','PaD'),('pad_new','additive')]:
            cc=MODELS.index(c);bb=MODELS.index(b)
            delta=block[:,bb]-block[:,cc]
            gain=100*(1-block[:,cc]/block[:,bb])
            mc=one[c+'_se'].mean();mb=one[b+'_se'].mean();eff=one[b+'_se']-one[c+'_se']
            record=dict(input_rep=inp,target_rep=tar,candidate=c,baseline=b,
                        n_pairs=NPAIRS,candidate_mse=mc,baseline_mse=mb,mse_reduction=mb-mc,
                        reduction_percent=100*(1-mc/mb),pct_ci_lo=np.quantile(gain,.025),
                        pct_ci_hi=np.quantile(gain,.975),abs_ci_lo=np.quantile(delta,.025),
                        abs_ci_hi=np.quantile(delta,.975),pairs_improved=(eff>0).sum(),
                        pairs_worsened=(eff<0).sum(),ties=(eff==0).sum())
            if c=='PaD' and b=='additive':
                rr=published[(published.input_rep==inp)&(published.target_rep==tar)&(published.metric=='MSE')&
                              (published.candidate==c)&(published.baseline==b)]
                assert len(rr)==1
                source=rr.iloc[0]
                for key,oldkey in [('candidate_mse','candidate_loss'),('baseline_mse','baseline_loss'),('reduction_percent','gain_percent'),
                                   ('pct_ci_lo','ci95_low_percent'),('pct_ci_hi','ci95_high_percent')]:
                    if not np.isclose(record[key],source[oldkey],atol=1e-8,rtol=1e-9):
                        raise ValueError((key,inp,record[key],source[oldkey]))
            result.append(record)
    folds=d.groupby(FOLD,as_index=False)[[m+'_se' for m in MODELS]].mean()
    folds['old_minus_new_mse']=folds.PaD_se-folds.pad_new_se
    folds['reduction_percent']=100*(1-folds.pad_new_se/folds.PaD_se)
    return pd.DataFrame(result),both,pd.concat(top,ignore_index=True),folds


def save(evidence,output):
    """Register only scoring: predictions have already been fitted and sealed."""
    output=Path(output)
    output.parent.mkdir(exist_ok=True,parents=True)
    d,meta,thash=collect(evidence['source'],evidence['fits'])
    summary,ledger,top,folds=compute(d,pd.read_csv(evidence['published']))
    summary.to_csv(output,index=False)
    for frame,name in [(ledger,'all_pairs.csv.gz'),(d,'all_oof.csv.gz'),(top,'top_changes.csv'),(folds,'folds.csv')]:
        opts={'method':'gzip','mtime':0} if name.endswith('.gz') else None
        frame.to_csv(output.parent/name,index=False,compression=opts)
    manifest={'job_receipts':meta,'training_target_access':'none; scoring reads targets only after all 20 predicted output receipts validate',
              'reference_sha256':thash,'draws':DRAWS,'seed':SEED,'interval':'95% paired conditional percentile using common HGNC node weights',
              'pair_losses':'mean squared error across the two OOF split repeats before ranking or aggregating',
              'positive_old_minus_new_se':'Improvement from the parent term: old minus new squared error',
              'original_additive_and_PaD_mse_and_intervals_match':True,'total_records':len(d),'n_direction_pairs':len(ledger)}
    (output.parent/'audit.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(summary.round(7).to_string(index=False))


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--source',type=Path,required=True)
    a.add_argument('--fits',type=Path,required=True)
    a.add_argument('--published',type=Path,required=True)
    a.add_argument('--out',type=Path,required=True)
    args=a.parse_args()
    with threadpool_limits(1):
        save(vars(args),args.out)

if __name__=='__main__':
    main()
