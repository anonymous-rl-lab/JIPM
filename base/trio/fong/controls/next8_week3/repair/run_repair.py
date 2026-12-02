import os,sys
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[n]='1'
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from scipy.linalg import eigh
from itertools import product
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'next8_local'))
import parent_adjust as pa
from local_heads import fac,ROOT,KEY,CONDS
RIDGES=np.array([.1,1.,10.,100.,1000.])
def block(x,n):
    sd=x[:n].std(0)
    return (x-x[:n].mean(0))/np.where(sd>1e-9,sd,1.)/np.sqrt(x.shape[1])
def designs(q,rna,n,v0):
    averages=[];gaps=[];pairs=[];mids=[]
    for e in ['Glc15','Gal3','Anti3']:
        a,b,ab=[q[e+'_'+c].to_numpy() for c in ('a','b','ab')]
        averages.append((a+b)/2);gaps.append(abs(a-b));pairs.append(ab);mids.append((a+b)/2-ab)
    deltas=[np.column_stack(g[1:])-g[0][:,None] for g in [averages,gaps,pairs,mids]]
    discrepancy=np.column_stack(mids[1:])-v0
    raw=np.column_stack([*deltas,discrepancy])
    g=[]
    for z in [*deltas,discrepancy]:
        g.extend([z.mean(1),(z[:,0]-z[:,1])/2])
    a=np.column_stack([raw,*g])
    knots=np.quantile(a[:n],[.25,.5,.75],axis=0)
    D=block(np.c_[a,*[np.maximum(a-k,0) for k in knots]],n)
    i,j=q.rna_a.to_numpy(int),q.rna_b.to_numpy(int)
    seen=np.unique(np.r_[i[:n],j[:n]])
    X=rna['X'].astype(float)
    X=X[:,np.isfinite(X[seen]).any(0)]
    X=np.where(np.isfinite(X),X,np.nanmedian(np.where(np.isfinite(X[seen]),X[seen],np.nan),axis=0))
    pc=PCA(n_components=min(8,len(seen)-1),svd_solver='full').fit(X[seen])
    r=pc.transform(X)/np.sqrt(np.maximum(pc.explained_variance_,1e-8))
    a,b=r[i],r[j]
    avg=(a+b)/2
    P=block(np.c_[avg,a*b,abs(a-b)],n)
    contexts=block(np.c_[deltas[-1],discrepancy],n)
    joint=block((block(avg,n)[:,:,None]*contexts[:,None,:]).reshape(len(q),-1),n)
    return dict(A=D,B=np.c_[D,P],C=np.c_[D,P,joint])
def evaluate_grid(x,y,n):
    tr=x[:n];ev,V=eigh(tr.T@tr,check_finite=False)
    mu=y.mean(0)
    cov=V.T@tr.T@(y-mu)
    ix=x[n:]@V
    a=np.stack([ix@(cov/(np.maximum(ev,0)[:,None]+ridge))+mu for ridge in RIDGES],axis=-1)
    return np.concatenate([a,np.zeros((*a.shape[:-1],1))],axis=-1)
def construct(t,q,rna,bag,choice):
    full=pd.concat([t,q],ignore_index=True);n=len(t)
    v0=np.column_stack([bag[e][choice[e]][1] for e in CONDS])
    order=np.column_stack([bag[e][choice[e]][0][n:] for e in CONDS])
    y=t[[e+'_midside' for e in CONDS]].to_numpy()-v0[:n]
    response=np.column_stack([y.mean(1),(y[:,0]-y[:,1])/2])
    xs=designs(full,rna,n,v0)
    return order,v0[n:],{k:evaluate_grid(v,response,n) for k,v in xs.items()}
def apply(v,task,i,j):
    a=task[:,0,i];b=task[:,1,j]
    return v+np.column_stack([a+b,a-b])
def select(order,v0,grid,va):
    physical=va[[e+'_midside' for e in CONDS]].to_numpy()
    truth=np.sign(physical*va[[e+'_order' for e in CONDS]].to_numpy())
    var=np.maximum(np.var(physical,axis=0),1e-8)
    def cost(choice):
        i,j=choice
        v=apply(v0,grid,i,j)
        right=(np.sign(v*order)==truth).all(1)
        mse=np.mean((v-physical)**2/var)
        correction=np.mean((v-v0)**2/var)
        return -right.sum(),mse,correction,-i-j,-i
    return min(product(range(grid.shape[2]),repeat=2),key=cost)
def train(k):
    q,rna,_,refs=fac.tables('hct116',ROOT/'next6_ddr')
    prec=pd.read_csv(HERE.parent/'precursors.csv.gz')
    q=q[q.ref.eq(refs[0])].merge(prec,on=KEY+['batch','ref'],validate='one_to_one')
    ycols=[e+'_'+c for e in CONDS for c in ['a','b','order','midside']]
    cov=KEY+['batch','fold','rna_a','rna_b']+[e+'_'+c for e in ['Glc15','Gal3','Anti3'] for c in ['a','b','ab']]
    rot=(q.fold-k)%5
    inputs=q[cov].merge(q.loc[rot.ge(2),KEY+['batch']+ycols],on=KEY+['batch'],how='left',validate='one_to_one')
    S=[];L=[]
    for s,tgt in fac.EXP['hct116'][-1]:
        d=inputs[inputs.batch.eq(s)].sort_values(KEY)
        f=(d.fold-k)%5
        tr,va,ft,hold=[d.loc[mask].copy() for mask in [f.ge(3),f.eq(2),f.ge(2),f.eq(0)]]
        assert hold[ycols].isna().all().all()
        vb=pa.base(tr,va)
        baseopt=pa.choose_base(d,vb,tr,va)
        ov,vv,vg=construct(tr,va,rna,vb,baseopt)
        conf={m:select(ov,vv,g,va) for m,g in vg.items()}
        bf=pa.base(ft,hold)
        order,vf,gf=construct(ft,hold,rna,bf,baseopt)
        for m in ['graph','A','B','C']:
            if m=='graph':
                mid=vf
            else:
                i,j=conf[m];mid=apply(vf,gf[m],i,j)
                L.append(dict(study='hct116',fold=k,source=s,model=m,shared=int(i),difference=int(j),base=repr(baseopt)))
            h=hold[KEY+['fold']].copy()
            h['source']=s;h['target']=tgt;h['study']='hct116';h['model']='fix_'+m
            for j,e in enumerate(CONDS):
                h[e]=order[:,j]*mid[:,j];h[e+'_order']=order[:,j];h[e+'_midpoint']=mid[:,j]
            S.append(h)
    p=HERE/f'scores{k}.csv.gz'; pd.concat(S).to_csv(p,index=False,compression={'method':'gzip','mtime':0})
    (HERE/f'scores{k}.sha256').write_text(sha256(p.read_bytes()).hexdigest())
    pd.DataFrame(L).to_csv(HERE/f'choices{k}.csv',index=False)

def score():
    out=[]
    for k in range(5):
        p=HERE/f'scores{k}.csv.gz'
        assert sha256(p.read_bytes()).hexdigest()==(HERE/f'scores{k}.sha256').read_text()
        out.append(pd.read_csv(p))
    x=pd.concat(out)
    p=HERE/'scores.csv.gz'
    x.to_csv(p,index=False,compression={'method':'gzip','mtime':0});(HERE/'scores.sha256').write_text(sha256(p.read_bytes()).hexdigest())
    keys=KEY+['source','target','fold']
    graph=pd.read_csv(ROOT/'next8_local/rotation/scores.csv.gz').query("study=='hct116' and model=='graph_simple'")
    xy=x.query("model=='fix_graph'").merge(graph,on=keys,validate='one_to_one',suffixes=('_new','_base'))
    dx=max(np.max(abs(xy[e+'_new']-xy[e+'_base'])) for e in CONDS)
    assert dx<1e-10
    (HERE/'graph_reproduction.json').write_text(json.dumps(dict(max_abs_score_error=dx,records=len(xy))))
    old=pd.read_csv(HERE.parent/'scores.csv.gz').query("model in ['early_simple','early_D','early_add','early_J']")
    x=pd.concat([x,old],ignore_index=True)
    q,_,_,refs=fac.tables('hct116',ROOT/'next6_ddr')
    truth=fac.characterize(q,refs).rename(columns={'batch':'target'})
    x=x.merge(truth,on=KEY+['target'],validate='many_to_one',suffixes=('','_target'))
    flags=['all','switch_repeat','switch_strict','stable_repeat','agree_repeat','midpoint_repeat']
    x['all']=True
    x['both']=np.logical_and.reduce([np.sign(x[e])==x[e+'_closest'] for e in CONDS])
    z=x.pivot(index=keys,columns='model',values='both').rename_axis(columns=None).reset_index()
    z=z.merge(x[x.model.eq('fix_graph')][keys+flags+[e+'_closest' for e in CONDS]],on=keys,validate='one_to_one')
    z['all']=True
    for f in flags:z[f]=z[f].fillna(False)
    z.to_csv(HERE/'ledger.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    mets=[];changes=[];models=list(x.model.unique())
    for k,g in [('all',z)]+list(z.groupby('fold')):
        for f in flags:
            h=g[g[f]]
            for unit,t in [('decision',h),('unanimous_pair',h.groupby(KEY+['fold'])[models].all().reset_index())]:
                for m in models:
                    for r in ['fix_graph','fix_A','fix_B','early_D']:
                        a,b=t[m],t[r]
                        mets.append(dict(fold=k,scope=f,unit=unit,model=m,ref=r,n=len(t),both=a.sum(),ref_both=b.sum(),fixed=(a&~b).sum(),broken=(~a&b).sum()))
                        if k=='all' and f=='switch_repeat' and m in ['fix_A','fix_C'] and m!=r:
                            u=t[a!=b][[c for c in keys if c in t]].copy();u['model']=m;u['ref']=r;u['unit']=unit;u['gain']=np.where(a[a!=b],1,-1);changes.append(u)
    o=pd.DataFrame(mets);o.to_csv(HERE/'metrics.csv',index=False);pd.concat(changes).to_csv(HERE/'switch_changes.csv',index=False)
    print(o[o.fold.eq('all')&o.ref.eq('fix_graph')].pivot(index=['unit','model'],columns='scope',values='both').to_string())
if __name__=='__main__':
    if sys.argv[1]=='score':score()
    else:train(int(sys.argv[1]))
