"""A strong non-RNA benchmark using the train-pair parental-difference graph."""
import os
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[var]='1'
from pathlib import Path
import sys, hashlib, json
import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.sparse.csgraph import connected_components
from scipy.special import expit
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'next7_debug'))
from factorized import EXP,tables,KEY,CONDS,COLUMNS,characterize
out=root/'next8_audit'
HEADS=['graph','graph_node','simple','lfc_sum']

def matrix(q):
    return np.column_stack(q)

def build(t,q,end):
    genes,ij=np.unique(t[KEY].to_numpy(),return_inverse=True)
    ij=ij.reshape(-1,2)
    lookup={g:i for i,g in enumerate(genes)}
    inds=np.array([[lookup.get(a,-1),lookup.get(b,-1)] for a,b in q[KEY].itertuples(index=False,name=None)])
    # Incidence matrix times a node vector gives its signed difference for a training edge.
    E=np.eye(len(genes)); B=E[ij[:,1]]-E[ij[:,0]]
    target=t[end+'_order'].to_numpy(); theta=np.linalg.lstsq(B,target,rcond=None)[0]
    components,cc=connected_components(abs(B).T@abs(B),directed=False)
    parents=pd.concat([t[[f'gene_{l}',f'Glc15_{l}',f'{end}_{l}']].set_axis(['gene','glucose','level'],axis=1) for l in ['a','b']])
    err=(parents.groupby('gene')['level'].max()-parents.groupby('gene')['level'].min()).abs().max()
    unique=parents.drop_duplicates('gene').set_index('gene').reindex(genes)
    fallback=np.linalg.lstsq(matrix([np.ones(len(genes)),unique.glucose]),theta,rcond=None)[0]
    center=unique.level.to_numpy()-theta
    direct_offset=np.array([np.mean(center[cc==z]) for z in range(components)])
    unseen=(inds<0); nonnegative=np.maximum(inds,0)
    glc=q[['Glc15_a','Glc15_b']].to_numpy()
    phi=np.where(unseen,fallback[0]+fallback[1]*glc,theta[nonnegative]); src_ab=q.Glc15_ab.to_numpy()
    order=phi[:,1]-phi[:,0]
    x=matrix([glc.mean(1),abs(glc[:,1]-glc[:,0]),src_ab,glc.mean(1)-src_ab,phi.mean(1),abs(order),phi.min(1)])
    A=np.zeros((len(q),len(genes)))
    for j,k in enumerate(inds.T):
        valid=k>=0
        A[np.flatnonzero(valid),k[valid]]=1
    absolute=phi+np.where(unseen,unique.level.mean(),direct_offset[cc[nonnegative]])
    lfc_mid=-absolute.sum(1)/2-(src_ab-glc.sum(1))
    checks=dict(genes=len(genes),components=int(components),unknown_rows=int(unseen.any(1).sum()),cross_component_rows=int((~unseen.any(1)&(cc[nonnegative[:,0]]!=cc[nonnegative[:,1]])).sum()),max_within_gene_spread=float(err),max_train_order_error=float(np.max(abs(B@theta-target))))
    return x,A,order,lfc_mid,checks

def path(train,query,end):
    combined=pd.concat([train,query],ignore_index=True)
    x,a,order,lfc,checks=build(train,combined,end)
    n=len(train); x_mean=x[:n].mean(0); x_scale=x[:n].std(0); x_scale[x_scale<1e-8]=1
    x=(x-x_mean)/x_scale
    y=train[end+'_midside'].to_numpy(); mu=y.mean()
    bag={}
    am=a[:n].mean(0); a=a-am
    for node_penalty in (None,1.,10.,100.):
        z=x if node_penalty is None else np.column_stack([x,a])
        for ridge in (.1,10.,100.):
            penalties=[ridge]*x.shape[1]+([] if node_penalty is None else [node_penalty]*a.shape[1]); gram=z[:n].T@z[:n]+np.diag(penalties)
            coef=solve(gram,z[:n].T@(y-mu),assume_a='pos'); v=z[n:]@coef+mu
            bag['graph' if node_penalty is None else 'graph_node',ridge,node_penalty or 0.]=(order[n:],v)
    bag['lfc_sum',0.,0.]=(order[n:],lfc[n:]); return bag,checks

def fit(study):
    q,_,_,refs=tables(study,root/'next6_ddr'); q=q[q.ref.eq(refs[0])]
    cov=KEY+['fold','batch','Glc15_a','Glc15_b','Glc15_ab']; targets=[end+'_'+v for end in CONDS for v in ['a','b','order','midside']]
    df=q[cov].merge(q.loc[q.fold.ge(2),KEY+['batch','fold']+targets],on=KEY+['batch','fold'],validate='one_to_one',how='left')
    rows=[]; choices=[]; checks=[]
    for source,target in EXP[study][-1]:
        d=df.loc[df.batch.eq(source)].sort_values(KEY); tr=d[d.fold.ge(3)]; va=d[d.fold.eq(2)]; fit=d[d.fold.ge(2)]; hold=d[d.fold.le(1)]
        assert hold[targets].isna().all().all()
        preds=hold[KEY+['fold']].assign(source=source,target=target).copy(); vv={}; opt={}
        for end in CONDS:
            bag,check=path(tr,va,end); final,c=path(fit,hold,end)
            checks.extend([dict(study=study,source=source,endpoint=end,stage=s,**v) for s,v in [('val',check),('test',c)]])
            for m in ['graph','graph_node','lfc_sum']:
                grid=[k for k in bag if k[0]==m]
                best=min(grid,key=lambda k:(np.mean((bag[k][1]-va[end+'_midside'])**2),k))
                vv[m,end]=np.sign(bag[best][0]*bag[best][1]);opt[m,end]=np.mean((bag[best][1]-va[end+'_midside'])**2)/max(1e-12,va[end+'_midside'].var())
                preds[m+'_'+end+'_order'],preds[m+'_'+end+'_mid']=final[best]
                preds[m+'_'+end]=np.sign(final[best][0]*final[best][1]);choices.append(dict(source=source,endpoint=end,model=m,weights=list(best[1:]),val_mse=opt[m,end]))
        def quality(m):
            correct=np.column_stack([vv[m,end]==np.sign(va[end+'_order']*va[end+'_midside']) for end in CONDS]).all(axis=1).sum()
            return -correct,sum(opt[m,end] for end in CONDS),m
        family=min(['graph','graph_node'],key=quality)
        for end in CONDS:
            for suffix in ['', '_order','_mid']:
                preds['simple_'+end+suffix]=preds[family+'_'+end+suffix]
        choices.append(dict(source=source,endpoint='both',model='simple',weights=family,val_mse=float(quality(family)[1])));rows.append(preds)
    pathout=out/(study+'_locked.csv');pd.concat(rows).to_csv(pathout,index=False);(out/(study+'_pred.sha256')).write_text(hashlib.sha256(pathout.read_bytes()).hexdigest()+'\n')
    pd.DataFrame(choices).to_csv(out/(study+'_validation.csv'),index=False);pd.DataFrame(checks).to_csv(out/(study+'_graph_audit.csv'),index=False)

def score(study):
    p=out/(study+'_locked.csv');assert hashlib.sha256(p.read_bytes()).hexdigest()==(out/(study+'_pred.sha256')).read_text().strip();d=pd.read_csv(p)
    truth=pd.read_csv(root/'next7_debug'/study/'per_pair.csv.gz');use=KEY+['source','target','fold','agree_repeat','switch_repeat','switch_strict','stable_repeat','midpoint_repeat']+[e+'_closest' for e in CONDS]+['old_additive_both','old_PaD_both','old_selected_both','additive_both','PaD_both']; d=d.merge(truth[use],on=KEY+['source','target','fold'],validate='one_to_one'); rows=[]
    for m in HEADS:
        d[m+'_both']=np.column_stack([d[f'{m}_{e}']==d[e+'_closest'] for e in CONDS]).all(1)
    for fold,g in d.groupby('fold'):
        for group_name in ['all','agree_repeat','switch_repeat','stable_repeat','switch_strict','midpoint_repeat']:
            s=g if group_name=='all' else g[g[group_name]]
            for name in HEADS+['additive','PaD']+(['old_additive','old_PaD','old_selected'] if fold==0 else []):
                y=s[name+'_both']; ref=s.additive_both; rows.append(dict(fold=fold,scope=group_name,method=name,correct=int(y.sum()),n=len(s),pairs=len(s.drop_duplicates(KEY)),fix_vs_factor=int((y&~ref).sum()),lose_vs_factor=int((~y&ref).sum())))
    pd.DataFrame(rows).to_csv(out/(study+'_results.csv'),index=False);d.to_csv(out/(study+'_scored.csv.gz'),index=False,compression={'method':'gzip','mtime':0})

if __name__=='__main__':
    for study in EXP:fit(study)
    all_scores=[]
    for study in EXP:
        locked=pd.read_csv(out/(study+'_locked.csv'))
        for model in HEADS:
            cols=KEY+['fold','source','target']
            m=locked[cols].assign(study=study,model='graph_'+model)
            for e in CONDS:m[e]=locked[f'{model}_{e}_order']*locked[f'{model}_{e}_mid']
            all_scores.append(m)
    pd.concat(all_scores,ignore_index=True).to_csv(out/'scores.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    for study in EXP:score(study)
