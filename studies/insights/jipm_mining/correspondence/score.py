"""Score a fixed trained predictor after an input correspondence is reversed."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

def prepare(args):
    atr = pd.read_csv(args.atr).rename(columns={'pred_sync':'f','pred_cross':'g','pred_independent':'b'})
    lab = pd.read_csv(args.atr_targets, usecols=['row_id','pair_id','rep1_target','rep2_target'])
    atr = atr.merge(lab,on=['row_id','pair_id'],how='left',validate='many_to_one')
    assert len(atr)==63000 and atr[['input_rep','repeat','fold','pair_id']].duplicated().sum()==0
    atr['y']=np.where(atr.input_rep==1,atr.rep2_target,atr.rep1_target)
    atr['study']='ATR'
    par = pd.read_csv(args.parpi)
    ref = pd.read_csv(args.parpi_ledger,usecols=['year','rep','pair_id','row_id','observed','pred_sync','pred_ind'])
    par = par.merge(ref,on=['year','rep','pair_id','row_id'],how='inner',validate='one_to_one')
    assert len(par)==25488 and abs(par.f-par.pred_sync).max()<1e-7 and abs(par.b-par.pred_ind).max()<1e-7
    par=par.rename(columns={'observed':'y','rep':'input_rep'})
    par['study']='PARPi '+par.year.astype(str)
    frame=pd.concat([atr,par],ignore_index=True)
    assert np.isfinite(frame[['f','g','b','y']]).all().all()
    for col in ['f','g','b']:
        frame[col+'_loss']=(frame[col]-frame.y)**2
    frame['avg_loss']=((frame.f+frame.g)/2-frame.y)**2
    frame['gap_var']=(frame.f-frame.g)**2/4
    assert np.abs((frame.f_loss+frame.g_loss)/2-frame.avg_loss-frame.gap_var).max()<1e-9
    return frame

def gene_draws(nodes):
    return np.random.default_rng(20261130).multinomial(len(nodes),np.full(len(nodes),1/len(nodes)),size=2000)

def summarize(table,nodes,draws):
    columns=['f_loss','g_loss','b_loss','avg_loss','gap_var']
    by_pair=table.groupby(['pair_id','hgnc_a','hgnc_b'])[columns].mean().reset_index()
    mat=by_pair[columns].to_numpy()
    f,g,b,avg,unc=mat.mean(axis=0)
    a,d=np.searchsorted(nodes,by_pair.hgnc_a),np.searchsorted(nodes,by_pair.hgnc_b)
    result=[]
    for start in range(0,len(draws),40):
        cut=draws[start:start+40]
        w=cut[:,a]*cut[:,d]
        result.append((w@mat)/w.sum(axis=1)[:,None])
    fs,gs,bs,_,_=np.vstack(result).T
    good=gs>fs
    threshold=(b-f)/(g-f) if g!=f else np.nan
    q025,q975=np.quantile((bs[good]-fs[good])/(gs[good]-fs[good]),[.025,.975]) if good.any() else (np.nan,np.nan)
    gap025,gap975=np.quantile(gs-fs,[.025,.975])
    row=dict(pairs=len(by_pair),f_mse=f,g_mse=g,independent_mse=b,extra_mse_when_crossed=g-f,
             gap_q025=gap025,gap_q975=gap975,break_even_pct=100*threshold,break_even_q025=100*q025,
             break_even_q975=100*q975,nonpositive_denominators=int((~good).sum()),
             crossing_in_zero_to_half=0<=threshold<=.5,avg_prediction_mse=avg,quarter_orientation_disagreement=unc)
    for p in [0.1,0.25,0.5]:
        row['mse_at_'+str(int(p*100))+'pct']=(1-p)*f+p*g
    return row

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['atr','atr-targets','parpi','parpi-ledger','output']:
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    frame=prepare(args)
    out=[]
    for family,rows in frame.groupby(frame.study.str.split().str[0]):
        nodes=np.unique(np.concatenate([rows.hgnc_a,rows.hgnc_b]))
        draws=gene_draws(nodes)
        for (study,rep),table in rows.groupby(['study','input_rep']):
            out.append({'study':study,'input_rep':rep,**summarize(table,nodes,draws)})
    df=pd.DataFrame(out)
    df.to_csv(args.output,index=False)
    print(df[['study','input_rep','pairs','break_even_pct','break_even_q025','break_even_q975','nonpositive_denominators']].to_string(index=False))

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
