import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
from pathlib import Path
import sys
from itertools import product
from hashlib import sha256
import pandas as pd
import numpy as np
import local_heads as lh
from local_heads import fac,KEY,ROOT,OUT,CONDS,COLUMNS
sys.path.insert(0,str(ROOT/'next8_audit'))
import simple_control as sc
ALPHAS=np.array([.1,1.,10.,100.])
def base(u,v):
    whole=pd.concat([u,v],ignore_index=True)
    paths={}
    for end in CONDS:
        paths[end]=sc.path(u,whole,end)[0]
    return paths
def choose_base(table,paths,u,v):
    choices={}
    n=len(u); loss={};correct={}
    for m,end in product(['graph','graph_node'],CONDS):
        ideal=v[end+'_midside'].to_numpy()
        pool=paths[end]
        candidates=[k for k in pool if k[0]==m]
        best=min(candidates,key=lambda k:(((pool[k][1][n:]-ideal)**2).mean(),k))
        pred=pool[best]
        choices[m,end]=best
        correct[m,end]=np.sign(pred[0][n:]*pred[1][n:])==np.sign(v[end+'_order']*v[end+'_midside'])
        loss[m,end]=((pred[1][n:]-ideal)**2).mean()/max(1e-12,ideal.var(ddof=1))
    family=min(['graph','graph_node'],key=lambda m:(-sum(correct[m,CONDS[0]]&correct[m,CONDS[1]]),sum(loss[m,end] for end in CONDS),m))
    return {end:choices[family,end] for end in CONDS}
def calc(g,rna,train,query,bag,chosen):
    allx=pd.concat([train,query],ignore_index=True)
    n=len(train)
    k=lh.local(allx,rna,np.arange(n))[1] # midpoint only
    buf={}
    v0=np.stack([bag[e][chosen[e]][1] for e in CONDS],axis=1)
    order=np.stack([bag[e][chosen[e]][0][n:] for e in CONDS],axis=1)
    y=train[[e+'_midside' for e in CONDS]].to_numpy()
    for name,mat in k.items():
        r=fac.ridge_path(mat,np.arange(n),np.arange(n,len(allx)),y-v0[:n],True,ALPHAS)
        pred=v0[n:,:,None]+r
        buf[name]=np.concatenate([pred,v0[n:,:,None]],axis=-1)
    return order,buf,v0[n:]
def fit():
    rec=[];choices=[]
    for study in fac.EXP:
        tab,rna,_,(ref,alt)=fac.tables(study,ROOT/'next6_ddr')
        keys=KEY+['batch','fold']
        lab=[end+'_'+p for end in CONDS for p in ['a','b','order','midside']]
        q=tab.loc[tab.ref.eq(ref),keys+['rna_a','rna_b']+['Glc15_'+x for x in ('a','b','ab')]].merge(
            tab.loc[tab.ref.eq(ref)&tab.fold.ge(2),keys+lab],on=keys,how='left',validate='one_to_one')
        for src,tgt in fac.EXP[study][-1]:
            d=q.loc[q.batch.eq(src)].sort_values(KEY).reset_index(drop=True)
            tr,va,full,hold=[d.loc[z].copy() for z in [d.fold.ge(3),d.fold.eq(2),d.fold.ge(2),d.fold.le(1)]]
            assert hold[lab].isna().all().all()
            valbag=base(tr,va)
            target=choose_base(d,valbag,tr,va)
            o,mids,_=calc(d,rna,tr,va,valbag,target)
            vz=va[[end+'_midside' for end in CONDS]].to_numpy()
            gy=np.sign(vz*va[[end+'_order' for end in CONDS]].to_numpy())
            def select(buf):
                mse=((buf-vz[:,:,None])**2).mean(0)/np.maximum(vz.var(0)[:,None],1e-8)
                correct=np.sign(o[:,:,None]*buf)==gy[:,:,None]
                def key(w):
                    i,j=w
                    return (-np.sum(correct[:,0,i]&correct[:,1,j]),mse[0,i]+mse[1,j],-i-j,-i)
                return min(product(range(5),repeat=2),key=key)
            opt={m:select(v) for m,v in mids.items()}
            fbag=base(full,hold)
            order,final,v0=calc(d,rna,full,hold,fbag,target)
            for name,vs in list(final.items())+[('base',v0[:,:,None])]:
                ix=opt.get(name,(0,0))
                vals=vs[:,np.arange(2),list(ix)]
                r=hold[KEY+['fold']].copy().assign(source=src,target=tgt,study=study,model='parent_local_'+name)
                for i,e in enumerate(CONDS):
                    r[e]=order[:,i]*vals[:,i]
                    r[e+'_order']=order[:,i]
                    r[e+'_mid']=vals[:,i]
                choices.append(dict(study=study,source=src,model=name,idx_Gal15=ix[0],idx_Anti15=ix[1],base_Gal15=str(target[CONDS[0]]),base_Anti15=str(target[CONDS[1]])))
                rec.append(r)
            print(study,src,opt,flush=True)
    p=OUT/'parent_scores.csv.gz'
    pd.concat(rec).to_csv(p,index=False,compression={'method':'gzip','mtime':0})
    pd.DataFrame(choices).to_csv(OUT/'parent_choices.csv',index=False)
    (OUT/'parent_sealed.sha256').write_text(sha256(p.read_bytes()).hexdigest()+'\n')
if __name__=='__main__':fit()
