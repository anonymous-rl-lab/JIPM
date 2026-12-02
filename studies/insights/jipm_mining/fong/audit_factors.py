"""Audit the two factors of the Fong closer-parent readout using the unchanged v12 release."""
import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd

PAIR = ['gene_a','gene_b']
ENDS = ['Gal15','Anti15']
SIGN = lambda x: np.sign(x).astype('int8')

def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result

def analyze(study, out, temp):
    runner = module(study/'run.py','original_fong_runner')
    model = module(study/'model/predict.py','original_fong_model')
    expected=json.loads((study/'reference/reference.json').read_text())
    for name in ['early.csv.gz','folds.csv']:
        runner.expand(name,temp,expected)
    rows,x = model.early_table(temp/'early.csv.gz')
    meta = json.loads((study/'model/index.json').read_text())
    genes = rows[PAIR].to_numpy()
    with np.load(study/'model/coefficients.npz',allow_pickle=False) as state:
        predicted = model.predict(rows,x,meta,state)
    predicted.to_csv(temp/'pred.csv',index=False)
    pred=pd.read_csv(temp/'pred.csv')
    pred=pred.merge(pd.read_csv(temp/'folds.csv'),on=PAIR,validate='many_to_one').query('fold==0')
    pred=pred.sort_values(PAIR+['source','target'])
    for end in ENDS:
        digest=sha256(np.ascontiguousarray(pred[end],dtype='<f8').tobytes()).hexdigest()
        assert digest==expected['fold_predictions']['0'][end]
    record=[]
    for j, lookup in enumerate(meta['parents']):
        singles,_=model.parent_values(genes,x[:,j],lookup)
        block=rows.assign(target=j+1)
        seen={(row[0],*row[1:4]) for row in lookup['signatures']}
        for k,leg in enumerate(('a','b')):
            block['source_'+leg]=['early_signature' if (g,*sig) in seen else 'gene_median' if g in lookup['by_gene'] else 'ridge' for g,sig in zip(genes[:,k],x[:,j,:,k])]
        for e,end in enumerate(ENDS):
            block[end+'_u']=SIGN(singles[:,e,1]-singles[:,e,0])
            for k,leg in enumerate(('a','b')):
                block[end+'_estimated_'+leg]=singles[:,e,k]
        record.append(block)
    pred=pred.merge(pd.concat(record),on=PAIR+['target'],validate='one_to_one')
    for end in ENDS:
        # If the estimated singles tie, midpoint sign is unrecoverable from a zero score.
        pred[end+'_v']=SIGN(pred[end])*pred[end+'_u']
    runner.expand('late_reserve.csv.gz',temp,expected)
    late=pd.read_csv(temp/'late_reserve.csv.gz').rename(columns={'batch':'target'})
    table=pred.merge(late,on=PAIR+['target'],validate='one_to_one').sort_values(PAIR+['target'])
    assert len(table)==5426 and np.array_equal(table.target.to_numpy().reshape(-1,2),np.tile([1,2],(2713,1)))
    for end in ENDS:
        a,b,ab=[table[end+'_'+s].to_numpy() for s in ('a','b','ab')]
        table[end+'_true_u']=SIGN(b-a)
        table[end+'_true_v']=SIGN((a+b)/2-ab)
    def tensor(keys):
        return np.stack([table[end+keys].to_numpy().reshape(-1,2) for end in ENDS],axis=-1)
    u,v=tensor('_true_u'),tensor('_true_v')
    uh,vh=tensor('_u'),tensor('_v')
    h=tensor('')
    sign_obs=u*v
    comp=SIGN(h)
    assert (uh*vh==comp).all()
    concord=(sign_obs[:,0]==sign_obs[:,1]).all(1)&(sign_obs!=0).all((1,2))
    switch=concord&(sign_obs[:,0,0]!=sign_obs[:,0,1])
    stable=concord&~switch
    good=((comp==sign_obs)&(comp!=0)).all((1,2))
    hit_u=(uh==u).all((1,2))
    hit_v=(vh==v).all((1,2))
    flipped_u=(u[:,:,0]!=u[:,:,1])
    flipped_v=(v[:,:,0]!=v[:,:,1])
    assert np.logical_xor(flipped_u,flipped_v)[switch].all()
    bin_label=np.where(switch,np.where(flipped_u.all(1),'parent_order',np.where(flipped_v.all(1),'midpoint_side','factor_differs_by_repeat')),
        np.where(stable,np.where(flipped_u.all(1),'both_flip',np.where((~flipped_v).all(1),'both_preserved','factor_differs_by_repeat')),'other'))
    ledger=table.drop_duplicates(PAIR)[PAIR].reset_index(drop=True)
    ledger['stratum']=np.select([switch,stable],['switch','stable'],default='other')
    ledger['factor']=bin_label
    ledger['JIPM_strict_hit']=good
    ledger['rank_all_correct']=hit_u
    ledger['midpoint_side_all_correct']=hit_v
    ledger['all_factors_correct']=hit_u&hit_v
    ledger['at_least_one_cancellation']=good&(~hit_u|~hit_v)
    ledger['true_rank_oracle_JIPM_midpoint']=((u*vh==sign_obs)&(sign_obs!=0)).all((1,2))
    ledger['true_midpoint_oracle_JIPM_rank']=((uh*v==sign_obs)&(sign_obs!=0)).all((1,2))
    assert switch.sum()==326 and (good&switch).sum()==164 and stable.sum()==813 and (good&stable).sum()==638
    out.mkdir(parents=True,exist_ok=True)
    ledger.to_csv(out/'pair_ledger.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    cols=['JIPM_strict_hit','all_factors_correct','at_least_one_cancellation','true_rank_oracle_JIPM_midpoint','true_midpoint_oracle_JIPM_rank']
    tab=ledger.query("stratum!='other'").groupby(['stratum','factor']).agg(n=('factor','size'),**{c:(c,'sum') for c in cols}).reset_index()
    tab.to_csv(out/'summary.csv',index=False)
    changes=pd.read_csv(study/'reference/switch_changes.csv')
    changes=changes.merge(ledger.loc[ledger.stratum.eq('switch'),PAIR+['factor','JIPM_strict_hit']],on=PAIR,validate='many_to_one')
    assert len(changes)==148 and (changes.JIPM_strict_hit==changes.change.eq('repaired')).all()
    gains=changes.groupby(['reference','factor','change']).size().unstack(fill_value=0)
    gains['net']=gains.repaired-gains.broken
    gains.to_csv(out/'published_switch_changes_by_factor.csv')
    assert gains.loc['tm_legacy_simple','net'].sum()==31 and gains.loc['end_all_best','net'].sum()==0
    print(tab.to_string(index=False))
    print('forecast parent ties across all 10852 endpoints',int((uh==0).sum()))
    differences=np.concatenate([(table[end+'_estimated_'+leg]-table[end+'_'+leg]).abs() for end in ENDS for leg in ('a','b')])
    audit={'heldout_pair_repeats':len(table),'single_estimates_across_parents_endpoints_repeats':len(differences),'max_absolute_single_error':float(differences.max()),
        'identical_single_values_to_1e-12':int((differences<1e-12).sum()),'source_counts_parent_by_pair_by_repeat':pd.concat([table['source_a'],table['source_b']]).value_counts().to_dict(),
        'correct_heldout_rank_signs':int((uh==u).sum()),'all_heldout_rank_signs':int(u.size), 'tied_estimated_parent_ranks':int((uh==0).sum())}
    (out/'parent_estimate_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    table.to_csv(out/'measurements_and_signs.csv.gz',index=False,compression={'method':'gzip','mtime':0})

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--study',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    with TemporaryDirectory() as tmp:
        analyze(args.study,args.out,Path(tmp))
if __name__=='__main__':
    main()
