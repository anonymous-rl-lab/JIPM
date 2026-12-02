"""Regenerate registered direction entries and verify their concordance with fully nested native refits."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('entry','engine','native','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--case', choices=('jonikas', 'costanzo'), required=True)
    args=parser.parse_args()
    here,base,native,out=[p.resolve() for p in (args.entry,args.engine,args.native,args.out)]
    out.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(here))
    from dispatch import run
    summary={}
    for case,data,branch,task in [('jonikas','KEGG','jonikas_full','yeast-pathway-order-v42'),('costanzo','Costanzo','costanzo657','yeast-expression-asymmetry-v42')]:
        if case != args.case:
            continue
        source=base/'data/prepared'
        trained=native/branch/'native'/case
        manifest={'relation_index':source/(data+'.csv'),'retained_features':source/(data+'.npz'),'fold_choices':trained/'PaD_choices.json'}
        result=out/(case+'_unified_predictions.csv')
        run(task,manifest,result)
        unified=pd.read_csv(result)
        index=['a','b','pair']
        native_pad=pd.read_csv(trained/'PaD_predictions.csv')
        matched=pd.read_csv(trained/'A_match_predictions.csv')
        cols=['score','reverse_score','direction','support']
        assert unified[index].equals(native_pad[index]) and matched[index].equals(native_pad[index])
        diff=float(np.max(abs(unified[cols]-native_pad[cols]).to_numpy()))
        assert diff<1e-9
        np.testing.assert_array_equal(np.sign(unified.direction),np.sign(native_pad.direction))
        target=native_pad.target.to_numpy()
        scores=native_pad[index+['target']].copy()
        if case=='jonikas':
            eligible=target==1
            truth=np.ones(len(scores))
        else:
            eligible=np.ones(len(scores),bool)
            truth=target*2-1
        correct={}
        summary[case]={'n_rows':len(target),'scorable':int(eligible.sum()),'unified_native_max_score_error':diff}
        for name,sub in [('PaD',unified),('matched_additive',matched)]:
            scores[name+'_margin']=sub.direction.to_numpy()
            right=sub.direction.to_numpy()*truth>0
            correct[name]=right
            summary[case][name]={'correct':int(right[eligible].sum()),'d_AUROC':float(roc_auc_score(target,sub.direction)),'F_AUROC':float(roc_auc_score(target,sub.score))}
        codes=np.select([~eligible,(correct['PaD'] & ~correct['matched_additive']), (~correct['PaD'] & correct['matched_additive'])],['unannotated','repaired','lost'],default='unchanged')
        scores['paired_effect_vs_additive']=codes
        for status in ('repaired','lost'):
            summary[case][status]=scores.loc[codes==status,['a','b']].values.tolist()
        scores.to_csv(out/(case+'_paired.csv'),index=False)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
if __name__=='__main__':
    main()
