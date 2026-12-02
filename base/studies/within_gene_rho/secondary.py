"""Secondary anchor-control check and a post-hoc single-partner comparator."""
from pathlib import Path
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
OUT = ROOT/'output'
STAGE = ROOT/'stage'


def sparse_pools(data):
    """Orient each pair twice, retaining gene identity and the input-replicate single rho."""
    chunks = []
    for (batch, direction), rows in data.groupby(['batch','direction'],sort=False):
        s = pd.read_csv(STAGE/f'anchor_singles_{batch}.csv').set_index('hgnc_id',verify_integrity=True)
        inp = rows.input_rep.unique().item()
        tar = rows.target_rep.unique().item()
        assert {inp,tar}=={1,2}
        for a,b in [('a','b'),('b','a')]:
            m=rows.copy()
            m['anchor_id'],m['partner_id'] = m['hgnc_'+a],m['hgnc_'+b]
            m['anchor'],m['partner'] = m['gene_'+a],m['gene_'+b]
            np.testing.assert_array_equal(m.anchor_id.map(s.approved_symbol).to_numpy(),m.anchor.to_numpy())
            np.testing.assert_array_equal(m.partner_id.map(s.approved_symbol).to_numpy(),m.partner.to_numpy())
            m['anchor_target_rho'] = m.anchor_id.map(s[f'anchor_rho{tar}'])
            m['single_rho_score'] = m.partner_id.map(s[f'anchor_rho{inp}'])
            chunks.append(m)
    out=pd.concat(chunks,ignore_index=True)
    assert not out.duplicated(['batch','direction','anchor_id','partner_id']).any()
    return out


def original_extended(candidate, original):
    c=candidate[['batch','direction','anchor','partner','anchor_target_rho','observed_rho']]
    r=original.copy()
    for model in ('sr','kpmf'):
        q=r[['batch','direction','anchor',model+'_partner']].rename(columns={model+'_partner':'partner'}).merge(c,on=['batch','direction','anchor','partner'],validate='one_to_one',how='left',sort=False)
        assert len(q)==len(r)
        np.testing.assert_allclose(r[model+'_rho'],q.observed_rho,atol=1e-12,rtol=0)
        r['anchor_target_rho']=q.anchor_target_rho
        sensitization=q.observed_rho.lt(0) & q.observed_rho.lt(q.anchor_target_rho)
        r[model+'_below_anchor_and_zero']=sensitization.astype('Int64').where(q.anchor_target_rho.notna())
        r[model+'_primary_and_below_anchor']=(sensitization & r[model+'_hit'].eq(1)).astype('Int64').where(q.anchor_target_rho.notna())
    r.to_csv(OUT/'anchor_single_control.csv',index=False)
    by=r.groupby(['batch','direction'],sort=False).agg(n_total=('anchor','size'),n_with_anchor_single=('anchor_target_rho','count'),
        sr_selected_below_anchor_and_zero=('sr_below_anchor_and_zero','sum'),kpmf_selected_below_anchor_and_zero=('kpmf_below_anchor_and_zero','sum'),
        sr_primary_and_below_anchor=('sr_primary_and_below_anchor','sum'),kpmf_primary_and_below_anchor=('kpmf_primary_and_below_anchor','sum'))
    by.to_csv(OUT/'anchor_single_control_summary.csv')
    print(by.to_string())


def posthoc_baseline(candidate):
    rows=[]
    shared=candidate.loc[candidate.single_rho_score.notna()]
    methods={'sr':'sr_rho_rankscore','kpmf':'kpmf_rho_rankscore','partner_single':'single_rho_score'}
    for (batch,direction,anchor),pool in shared.groupby(['batch','direction','anchor'],sort=False):
        if len(pool)<10: continue
        pool=pool.sort_values(['observed_rho','partner_id']).copy()
        pool['actual_rank']=np.arange(1,len(pool)+1)
        limit=(len(pool)+9)//10
        row=dict(batch=batch,direction=direction,anchor=anchor,n_candidates=len(pool),input_rep=pool.input_rep.unique().item(),target_rep=pool.target_rep.unique().item())
        for m,k in methods.items():
            pick=pool.sort_values([k,'partner_id']).iloc[0]
            row[m+'_partner']=pick.partner
            row[m+'_observed']=pick.observed_rho
            row[m+'_hit']=int(pick.observed_rho<0 and pick.actual_rank<=limit)
            row[m+'_best']=int(pick.observed_rho<0 and pick.actual_rank==1)
            row[m+'_anchor_extra']=int(pick.observed_rho<0 and pick.observed_rho<pick.anchor_target_rho) if pd.notna(pick.anchor_target_rho) else np.nan
        rows.append(row)
    r=pd.DataFrame(rows)
    r.to_csv(OUT/'single_partner_baseline_ledger.csv',index=False)
    summaries=[]
    for (batch,direction),g in r.groupby(['batch','direction'],sort=False):
        out=dict(batch=batch,direction=direction,n_anchors=len(g))
        for m in methods:
            for measure in ('hit','best'):
                out[m+'_'+measure]=g[m+'_'+measure].sum()
            out[m+'_mean_observed_rho']=g[m+'_observed'].mean()
        out['sr_vs_single_repairs']=((g.sr_hit==1)&(g.partner_single_hit==0)).sum()
        out['sr_vs_single_losses']=((g.sr_hit==0)&(g.partner_single_hit==1)).sum()
        summaries.append(out)
    by=pd.DataFrame(summaries)
    by.to_csv(OUT/'single_partner_baseline_summary.csv',index=False)
    print(by.to_string(index=False))


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    c=sparse_pools(pd.read_csv(ROOT/'pairs.csv.gz'))
    original_extended(c,pd.read_csv(OUT/'anchor_ledger.csv'))
    posthoc_baseline(c)
