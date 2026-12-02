#!/usr/bin/env python3
"""Joint block ridge: shared gene/functional background plus original joint kernel.

No old test targets or train+development final models are opened. This is
adaptive development, with every tested candidate retained.
"""
from pathlib import Path
import argparse,gc,json,pickle,shutil,sys,time
import numpy as np
import pandas as pd
from scipy.linalg import eigh,cho_factor,cho_solve
from threadpoolctl import threadpool_limits
from common import WORK,SOURCE,dump,sha,load_development,gene_design,metrics
sys.path.insert(0,str(SOURCE/'code'))
from atr_core import FeatureBank,nystrom,natural_features
from run_kernel import components_subset

def make_features(data,rows,tr,rep,year,seed,m,we,wd,variant='original'):
    key=f'{year}_D{rep}_s{seed}_m{m}_we{we:g}_wd{wd:g}'
    if variant!='original':key+='_'+variant
    cache=WORK/'cache'/key;cache.mkdir(parents=True,exist_ok=True)
    fp=cache/'J.npy';meta=cache/'metadata.json'
    if fp.exists() and meta.exists():
        md=json.loads(meta.read_text())
        assert md['row_id_sha']==__import__('hashlib').sha256(rows.row_id.to_numpy('<i8').tobytes()).hexdigest()
        return np.load(fp,mmap_mode='r'),cache,md
    bank=FeatureBank(data,rows,tr,rep,seed=seed,max_landmarks=m)
    ks,pars=components_subset(bank,64,we,wd,m,np.arange(len(rows)))
    K=ks['J'];del ks;gc.collect()
    F,whitener,num=nystrom(K,bank.land[:m]);np.save(fp,F)
    np.savez_compressed(cache/'basis.npz',whitener=whitener,landmark_indices=bank.land[:m])
    with (cache/'preprocessing.pkl').open('wb') as f:pickle.dump(bank.state,f,protocol=5)
    md={'year':year,'rep':rep,'seed':seed,'m':m,'we':we,'wd':wd,'pca':64,'pars':pars,'numerical':num,'bank_audit':bank.audit,
        'row_id_sha':__import__('hashlib').sha256(rows.row_id.to_numpy('<i8').tobytes()).hexdigest(),'F_shape':F.shape,'F_dtype':str(F.dtype)}
    dump(meta,md)
    del K,bank;gc.collect()
    return F,cache,md

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--year',type=int,default=2023);ap.add_argument('--rep',type=int,default=1)
    ap.add_argument('--seed',type=int,default=20281128);ap.add_argument('--m',type=int,default=1536)
    ap.add_argument('--we',type=float,default=.1);ap.add_argument('--wd',type=float,default=1.)
    ap.add_argument('--threads',type=int,default=2);ap.add_argument('--tag',default='shared_kernel_smoke')
    ap.add_argument('--background',choices=['gene','gene_D','gene_context'],default='gene_D')
    ap.add_argument('--variant',choices=['original','guide','position'],default='original')
    ap.add_argument('--context-penalty',type=float,default=10.)
    ap.add_argument('--alpha-grid',default='0.0001,0.001,0.01,0.1,1,10')
    ap.add_argument('--gene-grid',default='0.01,0.1,1,10,100')
    args=ap.parse_args();start=time.monotonic()
    out=WORK/'results'/f'{args.tag}_{args.year}_D{args.rep}_s{args.seed}_m{args.m}_{args.background}'
    if (out/'completion.json').exists():raise SystemExit('Preserve completed result; choose a new tag.')
    out.mkdir(parents=True,exist_ok=True)
    snapshots=out/'scientific_source';snapshots.mkdir(exist_ok=True)
    source_hashes={p.name:sha(p) for p in [Path(__file__),Path(__file__).with_name('common.py')]}
    for p in [Path(__file__),Path(__file__).with_name('common.py')]:shutil.copyfile(p,snapshots/p.name)
    def log(event,**kw):print(json.dumps({'event':event,'seconds':round(time.monotonic()-start,2),**kw}),flush=True)
    with threadpool_limits(limits=args.threads):
        data,rows,y,tr,va,base,manifest=load_development(args.year,args.rep);dump(out/'input_manifest.json',manifest)
        if args.variant!='original':
            mp=WORK/'agents'/'measurement'/f'matched_features_{args.year}_D{args.rep}.npz'
            mat=np.load(mp,allow_pickle=False);ix=pd.Index(mat['row_id']).get_indexer(rows.row_id);assert (ix>=0).all()
            names=list(mat['feature_names'])
            for suffix in ['ut_a','ut_b','drug_a','drug_b','ut_ab']:
                rows[f'rep{args.rep}_{suffix}']=mat['X'][ix,names.index(args.variant+'_'+suffix)]
            manifest['matched_feature_sha256']=sha(mp);dump(out/'input_manifest.json',manifest)
        F,cache,meta=make_features(data,rows,tr,args.rep,args.year,args.seed,args.m,args.we,args.wd,args.variant);log('joint_features_ready',shape=F.shape)
        G,a,b,gids=gene_design(rows,tr);ng=G.shape[1];D=natural_features(rows,args.rep)
        dmu=D[tr].mean(0);dsd=np.maximum(D[tr].std(0),1e-8);Dz=(D-dmu)/dsd
        if args.background=='gene':B=G;penalty=np.ones(ng)
        elif args.background=='gene_D':B=np.c_[G,Dz];penalty=np.r_[np.ones(ng),np.full(Dz.shape[1],1e-4)]
        else:
            # Per-gene varying coefficients on untreated interaction and partner drug
            # are symmetric in the unordered pair; all scalings use train only.
            interaction=Dz[:,9];ia=G*interaction[:,None]
            pa=rows[f'rep{args.rep}_drug_a'].to_numpy(float);pb=rows[f'rep{args.rep}_drug_b'].to_numpy(float)
            pm=np.r_[pa[tr],pb[tr]].mean();ps=max(np.r_[pa[tr],pb[tr]].std(),1e-8)
            P=np.zeros_like(G);P[np.arange(len(rows)),a]=(pb-pm)/ps;P[np.arange(len(rows)),b]=(pa-pm)/ps
            B=np.c_[G,Dz,ia,P];penalty=np.r_[np.ones(ng),np.full(Dz.shape[1],1e-4),np.full(2*ng,args.context_penalty)]
        del G;gc.collect()
        fm=F[tr].mean(0);bm=B[tr].mean(0);ym=float(y[tr].mean());yy=y[tr]-ym
        X=F[tr]-fm;H=B[tr]-bm
        C=X.T@X;A=H.T@H;T=H.T@X;r=X.T@yy;s=H.T@yy
        xv=F[va]-fm;hv=B[va]-bm;log('gram_ready',feature_count=F.shape[1],background_count=B.shape[1])
        alphas=np.array([float(x) for x in args.alpha_grid.split(',')]);glams=[float(x) for x in args.gene_grid.split(',')]
        records=[];best=None
        # Exact legacy ordinary J endpoint, using the same new preprocessing.
        ev,V=eigh(C,check_finite=False);ev=np.maximum(ev,0.)
        coef=V@((V.T@r)[:,None]/(ev[:,None]+alphas[None,:]));pred=xv@coef+ym
        for j,alpha in enumerate(alphas):
            loss=float(np.mean((pred[:,j]-y[va])**2));records.append({'family':'ordinary_J','alpha':alpha,'gene_lambda':None,'dev_mse':loss,'gain_vs_K_pct':100*(1-loss/base['K_PMF_b'])})
        oldmatch=min(x['dev_mse'] for x in records)
        if args.seed==20281128 and args.m==1536 and args.we==.1 and args.wd==1. and args.variant=='original':
            assert abs(oldmatch-base['ordinary_J'])<1e-9,(oldmatch,base['ordinary_J'])
        log('legacy_endpoint_checked',mse=oldmatch,expected=base['ordinary_J'])
        for lam in glams:
            chol=cho_factor(A+lam*np.diag(penalty),lower=True,check_finite=False)
            ainvT=cho_solve(chol,T,check_finite=False);ainvs=cho_solve(chol,s,check_finite=False)
            Q=C-T.T@ainvT;q=r-T.T@ainvs;Q=.5*(Q+Q.T)
            ev,V=eigh(Q,check_finite=False);ev=np.maximum(ev,0.)
            beta=V@((V.T@q)[:,None]/(ev[:,None]+alphas[None,:]));gamma=ainvs[:,None]-ainvT@beta
            vp=xv@beta+hv@gamma+ym
            tl=np.mean((X@beta+H@gamma+ym-y[tr,None])**2,axis=0)
            for j,alpha in enumerate(alphas):
                loss=float(np.mean((vp[:,j]-y[va])**2))
                rec={'family':args.background+'_J','alpha':float(alpha),'gene_lambda':float(lam),'dev_mse':loss,'train_mse':float(tl[j]),'gain_vs_K_pct':100*(1-loss/base['K_PMF_b'])}
                records.append(rec)
                if best is None or loss<best['dev_mse']:
                    best=rec.copy();bcoef=beta[:,j].copy();gcoef=gamma[:,j].copy()
            pd.DataFrame(records).to_csv(out/'trials.csv',index=False)
            log('background_lambda_complete',gene_lambda=lam,best=best)
        allpred=(F-fm)@bcoef+(B-bm)@gcoef+ym
        errf=np.linalg.norm((C+best['alpha']*np.eye(len(bcoef)))@bcoef+T.T@gcoef-r)/max(np.linalg.norm(r),1e-30)
        errb=np.linalg.norm(T@bcoef+(A+best['gene_lambda']*np.diag(penalty))@gcoef-s)/max(np.linalg.norm(s),1e-30)
        assert max(errf,errb)<1e-7,(errf,errb)
        pr=rows[['row_id','pair_id','hgnc_a','hgnc_b','group']].copy();pr['prediction']=allpred;pr['target']=y
        pr.to_csv(out/'predictions.csv',index=False)
        np.savez_compressed(out/'model.npz',kernel_beta=bcoef,background_beta=gcoef,kernel_mean=fm,background_mean=bm,intercept=ym,
                            Dmean=dmu,Dstd=dsd,gene_ids=gids,penalty=penalty,
                            partner_mean=pm if args.background=='gene_context' else 0.,partner_std=ps if args.background=='gene_context' else 1.)
        dump(out/'selected.json',best)
        done={'status':'DEVELOPMENT_SMOKE_COMPLETE','new_fit':True,'algorithm_frozen':False,'full_experiment_launched':False,
              'settings':vars(args),'best':best,'baseline':base,'five_percent_goal_met_this_job':best['dev_mse']<=.95*base['K_PMF_b'],
              'solver_residuals':[errf,errb],'kernel_cache':str(cache),'n_train':len(tr),'n_development':len(va),
              'old_test_targets_read':False,'elapsed_seconds':time.monotonic()-start,'code_sha256':source_hashes}
        assert source_hashes=={p.name:sha(p) for p in [Path(__file__),Path(__file__).with_name('common.py')]},'Running source changed'
        dump(out/'completion.json',done);log('complete',**done)

if __name__=='__main__':main()
