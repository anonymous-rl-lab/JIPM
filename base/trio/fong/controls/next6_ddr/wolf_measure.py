"""Coverage and repeated direct nearest-pair directions in Wolf HCT116 double-KO."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
import pandas as pd

K=['gene_a','gene_b']
CONDS={'Glc15':'w3_glu','Gal15':'w5_gal','Anti15':'w5_ant','Hyp15':'w5_hyp'}


def parse_count(p):
    t=pd.read_csv(p,sep='\t')
    assert t.sgRNA.is_unique
    x=t.Gene.str.split('-',expand=True)
    assert x.shape[1]==2
    t[['g1','g2']]=x
    return t


def measure(t,b,ref):
    names={d:f'{raw}_{b}' for d,raw in CONDS.items()}
    d0=f'w1_glu_{b}'
    n=t[[*names.values(),d0,f'input_{b}']]
    freq=np.log2(1+n*1e6/n.sum(axis=0))
    ref_col=d0 if ref=='w1' else f'input_{b}'
    candidate=freq[list(names.values())].sub(freq[ref_col],axis=0).rename(columns={v:k for k,v in names.items()})
    q=t[['g1','g2',d0]].join(candidate)
    q=q.loc[t[d0].ge(50)].copy()
    a=q.g1.eq('CTRL');b0=q.g2.eq('CTRL')
    ctrl=pd.concat([q.loc[a&~b0,['g2']+list(names)].rename(columns={'g2':'gene'}),
                    q.loc[b0&~a,['g1']+list(names)].rename(columns={'g1':'gene'})])
    s=ctrl.groupby('gene')[list(names)].median()
    c=ctrl.groupby('gene').size()
    lab=q.loc[~a & ~b0 & q.g1.ne(q.g2)].copy()
    lab['gene_a']=lab[['g1','g2']].min(axis=1)
    lab['gene_b']=lab[['g1','g2']].max(axis=1)
    agg=lab.groupby(K)[list(names)].median()
    out=agg.reset_index()
    out['n_ab']=lab.groupby(K).size().to_numpy()
    for label,gcol in zip('ab',K):
        out['n_'+label]=out[gcol].map(c)
        for d in names:
            out[f'{d}_{label}']=out[gcol].map(s[d])
    for d in names:
        out=out.rename(columns={d:d+'_ab'})
        a,bv,ab=[out[d+'_'+k] for k in ['a','b','ab']]
        out[d+'_order']=bv-a
        out[d+'_midside']=(a+bv)/2-ab
        out[d+'_closest']=np.sign(out[d+'_order']*out[d+'_midside'])
    return out.assign(batch=b,ref=ref)


def combine(d,refs,reps):
    valid=d[d.n_ab.ge(4)&d.n_a.ge(4)&d.n_b.ge(4)&d.ref.isin(refs)&d.batch.isin(reps)]
    tab=valid.pivot(index=K,columns=['ref','batch']).dropna()
    def vals(d,s):
        return tab[d+'_'+s].to_numpy().T
    u,v=(vals(j,'closest') for j in ('Gal15','Anti15'))
    good=(u==u[0]).all(axis=0)&(v==v[0]).all(axis=0)&(u[0]!=0)&(v[0]!=0)
    sw=good&(u[0]!=v[0])
    p=np.sign(vals('Gal15','order'))!=np.sign(vals('Anti15','order'))
    m=np.sign(vals('Gal15','midside'))!=np.sign(vals('Anti15','midside'))
    weakp=sw&p.all(axis=0)&(~m).all(axis=0)
    mid=sw&m.all(axis=0)&(~p).all(axis=0)
    valsout=tab.index.to_frame(index=False).assign(both_agree=good,true_switch=sw,parent_only=weakp,midpoint_only=mid,
                                                 gal_label=u[0].astype(int),anti_label=v[0].astype(int))
    return dict(refs='+'.join(refs),repeats='+'.join(map(str,reps)),n=len(tab),repeat_agreement=int(good.sum()),
                repeat_switch=int(sw.sum()),parent_only_switch=int(weakp.sum()),midpoint_only_switch=int(mid.sum())),valsout


if __name__=='__main__':
    p=ArgumentParser()
    for k in ['counts','out','k562']:
        p.add_argument(k,type=Path)
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    table=parse_count(args.counts)
    joined=pd.concat([measure(table,b,ref) for b in (1,2,3) for ref in ('w1','input')],ignore_index=True)
    joined.to_csv(args.out/'triplets.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    previous=pd.read_csv(args.k562,usecols=K).drop_duplicates()
    props=[]
    for refs in [('w1',),('input',),('w1','input')]:
        for reps in [(1,2,3),(1,2),(2,3),(1,3)]:
            status,rows=combine(joined,refs,reps)
            intersect=rows.merge(previous,on=K,validate='one_to_one')
            status.update(n_overlap_k562=len(intersect),overlap_rep_agree=int(intersect.both_agree.sum()),
                          overlap_rep_switch=int(intersect.true_switch.sum()))
            props.append(status)
            if refs==('w1',) and reps==(1,2,3):
                rows.to_csv(args.out/'main_paired_audit.csv',index=False)
    pd.DataFrame(props).to_csv(args.out/'label_audit.csv',index=False)
    (args.out/'source_counts_audit.json').write_text(json.dumps({'n_constructs':len(table),'n_gene_pairs_including_controls':int(table.Gene.nunique()),
                'n_noncontrol_pairs_before_quality':int(joined[K].drop_duplicates().shape[0]),
                'sha256':sha256(args.counts.read_bytes()).hexdigest()},indent=2)+'\n')
    print(pd.DataFrame(props).to_string(index=False))
