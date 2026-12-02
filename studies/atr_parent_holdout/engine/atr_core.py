"""Fold-local ATR features and swap-invariant kernel regression.

No label files are opened here. Kernel predictors are saved in landmark
coordinates, so replay does not require an unrecorded Nystrom whitener.
"""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
from scipy.linalg import eigh, solve
from scipy.spatial.distance import cdist, pdist
from sklearn.decomposition import PCA

SEED=20261128
ALPHAS=np.array([1e-4,1e-3,1e-2,1e-1,1.,10.])

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(8*1024*1024),b""): h.update(b)
    return h.hexdigest()

def dump(path,obj):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n")

def mse(y,p): return float(np.mean((np.asarray(y)-np.asarray(p))**2))

def natural_features(rows,rep):
    a=rows[f"rep{rep}_ut_a"].to_numpy(float); b=rows[f"rep{rep}_ut_b"].to_numpy(float)
    da=rows[f"rep{rep}_drug_a"].to_numpy(float); db=rows[f"rep{rep}_drug_b"].to_numpy(float)
    ab=rows[f"rep{rep}_ut_ab"].to_numpy(float); sa,sb=da-a,db-b
    return np.c_[a+b,abs(a-b),da+db,abs(da-db),(a-b)*(da-db),ab,
                 sa+sb,abs(sa-sb),ab+sa+sb,ab-a-b]

class FeatureBank:
    """Fit preprocessing on fit_indices; transform a fixed benchmark universe."""
    def __init__(self,data,rows,fit_indices,rep,seed=SEED,max_landmarks=1536,state=None):
        self.data=Path(data);self.rows=rows.reset_index(drop=True)
        self.fit_indices=np.asarray(fit_indices,int);self.rep=int(rep);self.seed=int(seed)
        z=np.load(self.data/"gene_expression.npz",allow_pickle=False)
        self.gids=z["gene_ids"].astype(str);gm={g:i for i,g in enumerate(self.gids)}
        a=np.array([gm[x] for x in self.rows.hgnc_a]);b=np.array([gm[x] for x in self.rows.hgnc_b])
        self.a,self.b=a,b
        tg=np.unique(np.r_[a[self.fit_indices],b[self.fit_indices]]);self.training_genes=tg
        raw=z["X"].astype(np.float64)-z["control_mean"][None,:];missing=~np.isfinite(raw)
        if state is None:
            med=np.nanmedian(np.where(np.isfinite(raw[tg]),raw[tg],np.nan),axis=0)
            med=np.where(np.isfinite(med),med,0.);x=np.where(np.isfinite(raw),raw,med)
            pca=PCA(n_components=64,svd_solver="randomized",random_state=SEED)
            pc=pca.fit(x[tg]).transform(x)
            q=pd.read_csv(self.data/"gene_quality.csv").set_index("hgnc_id").reindex(self.gids)
            qraw=np.c_[np.log1p(z["num_cells_filtered"]),
                       q[["response_rms_z_vs_core_control","source_fold_expr_weighted",
                          "expression_missing_fraction"]].to_numpy(float)]
            qmed=np.nanmedian(qraw[tg],axis=0);qraw=np.where(np.isfinite(qraw),qraw,qmed)
            qmu,qsd=qraw[tg].mean(0),qraw[tg].std(0);qsd=np.where(qsd>1e-8,qsd,1.)
            state=dict(rna_median=med,pc=pc,q=(qraw-qmu)/qsd,gene_ids=self.gids,
                       pca_components=pca.components_,pca_mean=pca.mean_,
                       pca_variance=pca.explained_variance_ratio_,
                       training_genes=tg,qmean=qmu,qsd=qsd,qmedian=qmed,
                       fit_indices=self.fit_indices.copy(),rep_input=rep)
        else:
            assert np.array_equal(state["gene_ids"],self.gids)
            assert np.array_equal(state["training_genes"],tg)
            assert np.array_equal(state["fit_indices"],self.fit_indices)
            assert state["rep_input"]==rep
            x=np.where(np.isfinite(raw),raw,state["rna_median"])
        self.state=state;self.pc,self.q=state["pc"],state["q"]
        tid=z["target_transcript_indices"]
        def response(gi,target):
            j=tid[target];clip=np.maximum(j,0)
            return np.where(j>=0,x[gi,clip],0.),((j<0)|missing[gi,clip]).astype(float)
        sa,msa=response(a,a);ab,mab=response(a,b);sb,msb=response(b,b);ba,mba=response(b,a)
        da,db=np.c_[sa,ab],np.c_[sb,ba]
        if "directmean" not in state:
            both=np.r_[da[self.fit_indices],db[self.fit_indices]]
            state["directmean"]=both.mean(0);state["directsd"]=np.where(both.std(0)>1e-8,both.std(0),1.)
        self.da=(da-state["directmean"])/state["directsd"]
        self.db=(db-state["directmean"])/state["directsd"]
        self.ma,self.mb=np.c_[msa,mab],np.c_[msb,mba]
        ra=self.rows[[f"rep{rep}_ut_a",f"rep{rep}_drug_a"]].to_numpy(float)
        rb=self.rows[[f"rep{rep}_ut_b",f"rep{rep}_drug_b"]].to_numpy(float)
        pab=self.rows[f"rep{rep}_ut_ab"].to_numpy(float)
        if "Dmean" not in state:
            both=np.r_[ra[self.fit_indices],rb[self.fit_indices]]
            state["Dmean"]=both.mean(0);state["Dsd"]=np.where(both.std(0)>1e-8,both.std(0),1.)
            state["Pmean"]=float(pab[self.fit_indices].mean())
            state["Psd"]=max(float(pab[self.fit_indices].std()),1e-8)
        ra=(ra-state["Dmean"])/state["Dsd"];rb=(rb-state["Dmean"])/state["Dsd"]
        pab=(pab-state["Pmean"])/state["Psd"]
        self.d=np.c_[ra,rb,pab].astype(np.float32);self.ds=np.c_[rb,ra,pab].astype(np.float32)
        self.land=np.random.default_rng(seed).permutation(self.fit_indices)[:max_landmarks]
        self.ref=self.land[:min(256,len(self.land))]
        self.emap={};self.dist_cache={}
        self.audit={"n_rows":len(rows),"n_fit":len(self.fit_indices),"n_training_genes":len(tg),
                    "rep_input":rep,"max_landmarks":len(self.land),
                    "fit_pair_hash":hashlib.sha256(self.fit_indices.tobytes()).hexdigest(),
                    "PCA_variance_32":float(state["pca_variance"][:32].sum()),
                    "PCA_variance_64":float(state["pca_variance"][:64].sum()),
                    "missing_RNA":int(missing.sum())}

    def E(self,k):
        if k not in self.emap:
            z=self.pc[:,:k]
            s=max(float(np.sqrt(np.mean(np.sum(z[self.training_genes]**2,axis=1))/k)),1e-8)
            z=z/s
            a=np.c_[z[self.a],self.q[self.a],self.da,self.ma]
            b=np.c_[z[self.b],self.q[self.b],self.db,self.mb]
            self.emap[k]=(np.c_[a,b].astype(np.float32),np.c_[b,a].astype(np.float32))
        return self.emap[k]

    def distance(self,source,k=64):
        key=(source,k if source=="E" else 0)
        if key not in self.dist_cache:
            x,xs=self.E(k) if source=="E" else (self.d,self.ds)
            med=max(float(np.median(pdist(np.r_[x[self.ref],xs[self.ref]],"sqeuclidean"))),1e-8)
            # Swap query only. Landmark remains in canonical orientation.
            d0=(cdist(x,x[self.land],"sqeuclidean")/med).astype(np.float32)
            d1=(cdist(xs,x[self.land],"sqeuclidean")/med).astype(np.float32)
            diag=(np.sum((x-xs)**2,axis=1)/med).astype(np.float32)
            self.dist_cache[key]=(d0,d1,diag,med)
        return self.dist_cache[key]

    def components(self,k,we,wd,m):
        ea,eb,ed,em=self.distance("E",k);da,db,dd,dm=self.distance("D")
        ec=np.exp(-we*ea[:,:m]);es=np.exp(-we*eb[:,:m])
        dc=np.exp(-wd*da[:,:m]);ds=np.exp(-wd*db[:,:m])
        ex=np.exp(-we*ed[self.fit_indices]);dx=np.exp(-wd*dd[self.fit_indices])
        en=float(np.mean(.5*(1+ex)));dn=float(np.mean(.5*(1+dx)));jn=float(np.mean(.5*(1+ex*dx)))
        ks={"E":.5*(ec+es)/en,"D":.5*(dc+ds)/dn,"J":.5*(ec*dc+es*ds)/jn}
        pars={"E_distance_median":em,"D_distance_median":dm,"E_norm":en,"D_norm":dn,"J_norm":jn}
        return ks,pars

def nystrom(K,land):
    W=K[land].astype(np.float64);W=.5*(W+W.T);val,vec=eigh(W,check_finite=False)
    if val[0]<-1e-4:raise ValueError(("non_PSD_kernel",float(val[0])))
    keep=val>max(float(val[-1])*1e-8,1e-10)
    # Keep projection AND ridge inference in float64. Rounding projected
    # features to float32 before multiplying by beta is not equivalent to
    # collapsing the whitener into beta, especially at weak regularization.
    inv=vec[:,keep]/np.sqrt(val[keep])[None,:]
    F=K.astype(np.float64)@inv;assert np.isfinite(F).all()
    return F,inv,{"rank":F.shape[1],"kernel_min_eigenvalue":float(val[0])}

def ridge_path(F,y,tr,va):
    assert np.isfinite(y[tr]).all() and np.isfinite(y[va]).all()
    mu=F[tr].mean(0,dtype=np.float64);ym=float(y[tr].mean())
    X=F[tr].astype(np.float64)-mu;gram=X.T@X;rhs=X.T@(y[tr]-ym)
    vals,vecs=eigh(gram,check_finite=False);vals=np.maximum(vals,0.)
    coef=vecs@((vecs.T@rhs)[:,None]/(vals[:,None]+ALPHAS[None,:]))
    vp=(F[va].astype(np.float64)-mu)@coef+ym;vl=np.mean((vp-y[va,None])**2,axis=0)
    yy=float(np.sum((y[tr]-ym)**2))
    tl=(yy-2*np.sum(coef*rhs[:,None],axis=0)+np.sum(coef*(gram@coef),axis=0))/len(tr)
    ib=int(np.flatnonzero(vl<=vl.min()+1e-10)[-1])
    residual=np.linalg.norm((gram+ALPHAS[ib]*np.eye(gram.shape[0]))@coef[:,ib]-rhs)/max(np.linalg.norm(rhs),1e-30)
    if residual>1e-7:raise RuntimeError(("ridge_residual",residual))
    return vl,tl,int(F.shape[1]),float(residual)

def fit_ridge(F,y,fit,alpha):
    mu=F[fit].mean(0,dtype=np.float64);ym=float(y[fit].mean());X=F[fit].astype(np.float64)-mu
    gram=X.T@X;rhs=X.T@(y[fit]-ym)
    coef=solve(gram+alpha*np.eye(F.shape[1]),rhs,assume_a="pos",check_finite=False)
    pred=(F.astype(np.float64)-mu)@coef+ym
    res=np.linalg.norm((gram+alpha*np.eye(F.shape[1]))@coef-rhs)/max(np.linalg.norm(rhs),1e-30)
    return pred,coef,float(ym-mu@coef),float(res)

def feature_from_cfg(bank,cfg):
    k,we,wd,m=int(cfg["pca"]),float(cfg["we"]),float(cfg["wd"]),int(cfg["m"])
    ks,pars=bank.components(k,we,wd,m);land=bank.land[:m];fam=cfg["family"]
    if fam=="additive":
        e,ew,_=nystrom(ks["E"],land);d,dw,_=nystrom(ks["D"],land);t=float(cfg["t"])
        F=np.c_[np.sqrt(t)*e,np.sqrt(1-t)*d];maps={"E":ew,"D":dw,"rank_E":e.shape[1]}
    else:
        key={"E_only":"E","D_RBF":"D","joint":"J"}.get(fam)
        K=ks[key] if key else (1-cfg["rho"])*(cfg["t"]*ks["E"]+(1-cfg["t"])*ks["D"])+cfg["rho"]*ks["J"]
        F,w,_=nystrom(K,land);maps={"complete":w}
    return F,maps,ks,pars

def fit_kernel_model(bank,cfg,y,fit):
    F,maps,ks,pars=feature_from_cfg(bank,cfg)
    p,beta,intercept,residual=fit_ridge(F,y,fit,float(cfg["alpha"]))
    obj={"cfg":cfg,"pars":pars,"landmark_indices":bank.land[:int(cfg["m"])],
         "intercept":intercept,"solver_residual":residual}
    if cfg["family"]=="additive":
        ne=maps["rank_E"];t=float(cfg["t"])
        obj["E_beta"]=maps["E"].astype(float)@(np.sqrt(t)*beta[:ne])
        obj["D_beta"]=maps["D"].astype(float)@(np.sqrt(1-t)*beta[ne:])
        replay=ks["E"].astype(float)@obj["E_beta"]+ks["D"].astype(float)@obj["D_beta"]+intercept
    else:
        obj["beta"]=maps["complete"].astype(float)@beta
        key={"E_only":"E","D_RBF":"D","joint":"J"}.get(cfg["family"])
        K=ks[key] if key else (1-cfg["rho"])*(cfg["t"]*ks["E"]+(1-cfg["t"])*ks["D"])+cfg["rho"]*ks["J"]
        replay=K.astype(float)@obj["beta"]+intercept
    err=float(np.max(np.abs(p-replay)));obj["basis_to_landmark_replay_max_abs"]=err
    if err>1e-7:raise RuntimeError(("collapsed_prediction_replay",err))
    return replay,obj

def replay_kernel_model(bank,obj,swap_query=False):
    c=obj["cfg"];k,we,wd=int(c["pca"]),float(c["we"]),float(c["wd"])
    E,Es=bank.E(k);D,Ds=bank.d,bank.ds;li=obj["landmark_indices"];p=obj["pars"]
    if swap_query:E,Es=Es,E;D,Ds=Ds,D
    El=bank.E(k)[0][li];Dl=bank.d[li]
    # Match the training path's distance-before-exponent float32 ordering.
    ec=np.exp(-we*(cdist(E,El,"sqeuclidean")/p["E_distance_median"]).astype(np.float32))
    es=np.exp(-we*(cdist(Es,El,"sqeuclidean")/p["E_distance_median"]).astype(np.float32))
    dc=np.exp(-wd*(cdist(D,Dl,"sqeuclidean")/p["D_distance_median"]).astype(np.float32))
    ds=np.exp(-wd*(cdist(Ds,Dl,"sqeuclidean")/p["D_distance_median"]).astype(np.float32))
    ke=.5*(ec+es)/p["E_norm"];kd=.5*(dc+ds)/p["D_norm"];kj=.5*(ec*dc+es*ds)/p["J_norm"]
    if c["family"]=="additive":
        return ke.astype(float)@obj["E_beta"]+kd.astype(float)@obj["D_beta"]+obj["intercept"]
    key={"E_only":ke,"D_RBF":kd,"joint":kj}.get(c["family"])
    K=key if key is not None else (1-c["rho"])*(c["t"]*ke+(1-c["t"])*kd)+c["rho"]*kj
    return K.astype(float)@obj["beta"]+obj["intercept"]
