from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = pd.read_csv(ROOT/'pairs.csv.gz')
OUT = ROOT/'output'
OUT.mkdir(exist_ok=True)
def ledger_for(data):
    records=[]
    for (year,direction),task in data.groupby(['batch','direction'],sort=False):
        all_anchors=pd.concat([task.rename(columns={'gene_a':'anchor','gene_b':'partner','hgnc_b':'partner_id'}),task.rename(columns={'gene_b':'anchor','gene_a':'partner','hgnc_a':'partner_id'})],ignore_index=True)
        for anchor, neighborhood in all_anchors.groupby('anchor'):
            n=len(neighborhood)
            if n<10:
                continue
            ranks=neighborhood.sort_values(['observed_rho','partner_id']).copy()
            ranks['real_rank']=np.arange(1,n+1)
            cutoff=(n+9)//10
            ranks['hit']=ranks.observed_rho.lt(0) & ranks.real_rank.le(cutoff)
            row={'batch':year,'direction':direction,'target_rep':int(task.target_rep.iloc[0]),'anchor':anchor,'n_candidates':n,'n_true_hits':int(ranks.hit.sum()),'true_best_partner':ranks.iloc[0].partner,'true_best_rho':ranks.iloc[0].observed_rho}
            for model in ('sr','kpmf'):
                pred=ranks.sort_values([model+'_rho_rankscore','partner_id']).iloc[0]
                row.update({model+'_partner':pred.partner,model+'_pair_id':pred.pair_id,model+'_rankscore':pred[model+'_rho_rankscore'],model+'_rho':pred.observed_rho,model+'_actual_rank':pred.real_rank,model+'_hit':int(pred.hit),model+'_best':int(pred.real_rank==1 and pred.observed_rho<0)})
            records.append(row)
    d=pd.DataFrame(records)
    d['change']=np.select([(d.sr_hit>d.kpmf_hit),(d.sr_hit<d.kpmf_hit)],['repair','loss'],default='tied')
    return d
def summarize(g):
    return dict(anchors=len(g),mean_partners=g.n_candidates.mean(),sr_hits=g.sr_hit.sum(),kpmf_hits=g.kpmf_hit.sum(),repairs=g.change.eq('repair').sum(),losses=g.change.eq('loss').sum(),sr_best=g.sr_best.sum(),kpmf_best=g.kpmf_best.sum(),sr_avg_rho=g.sr_rho.mean(),kpmf_avg_rho=g.kpmf_rho.mean(),sr_negative=g.sr_rho.lt(0).sum(),kpmf_negative=g.kpmf_rho.lt(0).sum(),pools_with_no_hit=g.n_true_hits.eq(0).sum(),random_hit=(g.n_true_hits/g.n_candidates).mean(),same_choice=(g.sr_partner==g.kpmf_partner).sum(),sr_distinct_partners=g.sr_partner.nunique(),kpmf_distinct_partners=g.kpmf_partner.nunique(),sr_two_common=g.sr_partner.isin(['BARD1','BRCA2']).sum(),kpmf_two_common=g.kpmf_partner.isin(['BARD1','BRCA2']).sum())
def write(d,suffix):
    d.to_csv(OUT/f'anchor_ledger{suffix}.csv',index=False)
    d[d.change.ne('tied')].to_csv(OUT/f'repairs_losses{suffix}.csv',index=False)
    bytask=pd.DataFrame([{'batch':a,'direction':b,**summarize(g)} for (a,b),g in d.groupby(['batch','direction'],sort=False)])
    bytask.to_csv(OUT/f'task_summary{suffix}.csv',index=False)
    print(bytask[['batch','direction','anchors','sr_hits','kpmf_hits','repairs','losses','sr_best','kpmf_best','sr_avg_rho','kpmf_avg_rho','random_hit','same_choice']].to_string(index=False))
if __name__=='__main__':
    write(ledger_for(DATA),'')
    # Source QC sensitivity: every guide construct used for the original prediction has official rho.
    write(ledger_for(DATA[DATA.n_constructs==DATA.n_official_constructs]),'_complete_constructs')
