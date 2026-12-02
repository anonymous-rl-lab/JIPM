"""Export preselection ranks for every eligible candidate with the already selected history fit."""
import argparse
import json
from pathlib import Path
import train as model
import pandas as pd

def export(args):
    frozen=json.loads((args.seal/'seal.json').read_text())
    assert model.sha(args.seal/'base_nominations.csv')==frozen['nominations_sha256']
    assert model.sha(Path(model.__file__))==frozen['model_sha256']
    rows=[]
    for year in (2022,2023):
        source=frozen[str(year)]
        path=args.train_dir/f'base_train_{year}.csv.gz'
        audit=args.seal/f'source_cv_{year}.csv'
        if not args.compact_training_inputs:
            assert model.sha(path)==source['source_training_sha256']
        assert model.sha(audit)==source['source_cv_sha256']
        trace=pd.read_csv(audit)
        settings={}
        for raw,par in source['settings'].items():
            reps=tuple(int(v) for v in raw.strip('()').split(',') if v.strip())
            sr=trace.loc[trace.selected & trace.replicates.eq(int(''.join(map(str,reps))))].iloc[0]
            assert list(par)==[sr['rank'],sr.ridge,sr.weight]
            settings[reps]=tuple(par)
        train=pd.read_csv(path,usecols=['hgnc_a','hgnc_b','group','pair_id','rho1','rho2'],float_precision='round_trip')
        pools,blocked=model.query_pools(year,args.inputs)
        assert not set(train.pair_id)&blocked and len(train)==source['source_rows']
        genes=pd.Index(sorted(set(train.hgnc_a)|set(train.hgnc_b)|set.union(*(set(p.partner_id)|set(p.anchor_id) for p in pools.values()))))
        singles={r:model.observed_parent(year,r,args.singles) for r in (1,2)}
        fits={(r,l):model.fit_hist(train,genes,r,l) for r in (1,2) for l in set(p[1] for p in settings.values())}
        for reps,p in pools.items():
            ix=model.setup(p,genes)
            sg={r:model.single_prior(p,singles[r]) for r in reps}
            par=settings[reps]
            rk,rr=model.predict_ranks(fits,par,reps,ix,sg)
            nk,nr=model.predict_ranks(fits,(0,*par[1:]),reps,ix,sg)
            result=p[['anchor_id','partner_id','full_rank','single_rank','shortlisted']].copy()
            result['scope']='cross' if len(reps)==2 else 'within'
            result['source_year']=year
            result['input_rep']=0 if len(reps)==2 else reps[0]
            result['base_rank']=rk;result['base_sumrank']=rr
            result['base_nopair_rank']=nk;result['base_nopair_sumrank']=nr
            if args.components:
                for r in reps:
                    for col,latent_rank in [('base',par[0]),('base_nopair',0)]:
                        rpar=(latent_rank,par[1],par[2])
                        _,r_rank=model.predict_ranks(fits,rpar,(r,),ix,sg)
                        result[f'{col}_rep{r}_rank']=r_rank
            rows.append(result)
    keys=['scope','source_year','input_rep','anchor_id']
    data=pd.concat(rows,ignore_index=True)
    file=args.seal/'base_nominations.csv'
    original=pd.read_csv(file)
    for name,first,second in [('base_training_prior','base_rank','base_sumrank'),('base_no_pair','base_nopair_rank','base_nopair_sumrank'),('base_fullpool','base_rank','base_sumrank')]:
        eligible=data if name=='base_fullpool' else data[data.shortlisted]
        selected=eligible.sort_values(keys+[first,second,'full_rank','partner_id']).drop_duplicates(keys)
        expected=original.loc[original.method.eq(name),keys+['partner_id']].sort_values(keys).reset_index(drop=True)
        assert selected[keys+['partner_id']].reset_index(drop=True).equals(expected),(name,'nomination replay')
    columns=keys+['partner_id','base_rank','base_sumrank','base_nopair_rank','base_nopair_sumrank']
    if args.components:
        components=[f'{c}_rep{r}_rank' for c in ['base','base_nopair'] for r in (1,2)]
        for col in components: data[col]=data[col].astype('Int64')
        columns+=components
    export=data[columns].sort_values(keys+['partner_id'])
    assert not export.duplicated(keys+['partner_id']).any()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    export.to_csv(args.out,index=False,compression={'method':'gzip','mtime':0})
    receipt={'rows':len(export),'scores_sha256':model.sha(args.out),'frozen_nomination_sha256':frozen['nominations_sha256'],'equivalent_selections':len(original),'source_config_identical':True}
    (args.out.parent/('candidate_components_receipt.json' if args.components else 'candidate_score_receipt.json')).write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('train-dir','inputs','singles','seal','out'):p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--components',action='store_true',help='Add ranks per constituent source repeat, so thresholds can be recomputed on new training pools.')
    p.add_argument('--compact-training-inputs',action='store_true',help='Permit exact equivalent slim tables; all selection replays must match.')
    export(p.parse_args())
