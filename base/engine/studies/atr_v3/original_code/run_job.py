"""Select on inner labels; refit on outer train; emit predictions without scoring."""
from pathlib import Path
import os,sys,argparse,json,time,pickle,gc,shutil
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from atr_core import (FeatureBank,ALPHAS,dump,sha,mse,natural_features,nystrom,
                      ridge_path,fit_kernel_model,replay_kernel_model)

ROOT=Path(__file__).resolve().parents[1]
PCAS=[32,64]; WES=[.1,.5]; WDS=[1.,2.,4.]; TS=[.1,.5,.9]; RHOS=[.1,.25,.5,.75,1.]

def config_key(r):
    return (r["dev_mse"],-r.get("alpha",0.),r.get("rank",0),r.get("m",0),
            r.get("pca",0),r.get("we",0.),r.get("wd",0.),r.get("t",0.),
            r.get("rho",0.),r["candidate_id"])

def main(args):
    start=time.time();name=args.split;rep=args.rep;target=3-rep
    if (ROOT/"RUN_DISABLED").exists():
        print("Execution paused by implementation audit.",flush=True)
        raise SystemExit(75)
    spec=json.loads((ROOT/"protocol/splits"/(name+".json")).read_text())
    out=ROOT/"results"/f"{name}_D{rep}_Y{target}"
    if (out/"completion.json").exists() and not args.force:
        print(json.dumps({"already_complete":str(out)}),flush=True);return
    if (out/"completion.json").exists() and args.force:
        backup=ROOT/"audit/previous_job_runs"/(out.name+"_"+str(time.time_ns()))
        backup.parent.mkdir(parents=True,exist_ok=True)
        shutil.move(str(out),str(backup))
    out.mkdir(parents=True,exist_ok=True)
    all_rows=pd.read_csv(ROOT/"data/eligible_features.csv")
    rows=all_rows.set_index("row_id").loc[spec["universe"]].reset_index()
    ix={int(x):i for i,x in enumerate(rows.row_id)}
    tr=np.array([ix[x] for x in spec["inner_train"]])
    va=np.array([ix[x] for x in spec["inner_dev"]])
    fit=np.array([ix[x] for x in spec["outer_train"]])
    te=np.array([ix[x] for x in spec["outer_test"]])
    assert len(set(ix))==len(rows)
    assert not(set(tr)&set(va) or set(tr)&set(te) or set(va)&set(te))
    assert set(fit)==set(tr)|set(va)
    assert set(fit)|set(te)==set(range(len(rows)))
    labels=pd.read_csv(ROOT/"protocol/training_labels"/(name+".csv"))
    assert set(labels.row_id)==set(spec["outer_train"])
    y=rows[["row_id"]].merge(labels[["row_id",f"rep{target}_target"]],
                           on="row_id",how="left",validate="one_to_one")[f"rep{target}_target"].to_numpy(float)
    assert np.isnan(y[te]).all() and np.isfinite(y[fit]).all()
    bank=FeatureBank(ROOT/"data",rows,tr,rep,seed=spec["landmark_seed"])
    assert bank.audit["n_training_genes"]==178
    dump(out/"inner_preprocessing_audit.json",bank.audit)
    audit={"split":name,"rep_input":rep,"target_rep":target,
           "n_inner_train":len(tr),"n_inner_dev":len(va),"n_outer_test":len(te),
           "test_targets_loaded":False,"training_label_file_sha256":sha(ROOT/"protocol/training_labels"/(name+".csv")),
           "protocol_sha256":sha(ROOT/"protocol/experiment_protocol_v3.json"),
           "source_code_sha256":{"run_job.py":sha(__file__),"atr_core.py":sha(ROOT/"code/atr_core.py")},
           "max_ridge_residual":0.,"swap_errors":[]}
    dump(out/"run_input_manifest.json",audit)
    trials=[];records=[];counter=0;cache={}

    def log(event,**more):
        print(json.dumps({"split":name,"input_rep":rep,"elapsed_seconds":round(time.time()-start,1),
                          "event":event,**more}),flush=True)

    def evaluate(family,cfg,F,stage):
        nonlocal counter
        vl,tl,rank,res=ridge_path(F,y,tr,va)
        audit["max_ridge_residual"]=max(audit["max_ridge_residual"],res)
        base={"family":family,**cfg,"rank":rank,"candidate_id":counter,"stage":stage}
        for a,l,lt in zip(ALPHAS,vl,tl):
            trials.append({**base,"alpha":float(a),"dev_mse":float(l),"train_mse":float(lt)})
        bi=int(np.flatnonzero(vl<=vl.min()+1e-10)[-1])
        rec={**base,"alpha":float(ALPHAS[bi]),"dev_mse":float(vl[bi]),"train_mse":float(tl[bi])}
        records.append(rec);counter+=1
        return rec

    def add_existing(family,rec,extra):
        nonlocal counter
        old_id=rec["candidate_id"]
        copied=[{**t,"family":family,**extra,"candidate_id":counter,"copied_from_candidate":old_id}
                for t in trials if t["candidate_id"]==old_id]
        trials.extend(copied)
        r={**rec,"family":family,**extra,"candidate_id":counter,"copied_from_candidate":old_id}
        records.append(r);counter+=1;return r

    def src_feature(key,K,m):
        if key not in cache:cache[key]=nystrom(K,bank.land[:m])[0]
        return cache[key]

    # Functional secondary baselines: no target-pair information is used.
    draw=natural_features(rows,rep)
    nat=draw[:,8]
    for fam in ["natural","calibrated_natural"]:
        if fam=="natural":p=nat
        else:
            lm=LinearRegression().fit(nat[tr,None],y[tr]);p=lm.predict(nat[:,None])
        rec={"family":fam,"candidate_id":counter,"dev_mse":mse(y[va],p[va]),
             "train_mse":mse(y[tr],p[tr]),"stage":"functional_baselines","rank":1}
        records.append(rec);trials.append(rec.copy());counter+=1
    for leaves in [15,31]:
      for l2 in [1.,10.]:
       for it in [200,400]:
        cfg=dict(max_leaf_nodes=leaves,l2_regularization=l2,max_iter=it,
                 learning_rate=.05,min_samples_leaf=30,early_stopping=False,random_state=20261128)
        est=HistGradientBoostingRegressor(**cfg).fit(draw[tr],y[tr])
        rec={"family":"D_HGB","candidate_id":counter,**cfg,
             "dev_mse":mse(y[va],est.predict(draw[va])),
             "train_mse":mse(y[tr],est.predict(draw[tr])),"stage":"functional_baselines","rank":0}
        records.append(rec);trials.append(rec.copy());counter+=1
    log("functional_baselines_complete")

    def run_bandwidth(k,we,wd,m,do_add=True,do_joint=True,do_pad=True):
        ks,_=bank.components(k,we,wd,m);base={"pca":k,"we":we,"wd":wd,"m":m}
        e=src_feature(("E",k,we,m),ks["E"],m)
        d=src_feature(("D",wd,m),ks["D"],m)
        stage=f"landmarks_{m}"
        # Each source is scored once per unique source configuration.
        if not any(r["family"]=="E_only" and r.get("pca")==k and r.get("we")==we and r.get("m")==m for r in records):
            evaluate("E_only",base,e,stage)
        if not any(r["family"]=="D_RBF" and r.get("wd")==wd and r.get("m")==m for r in records):
            evaluate("D_RBF",base,d,stage)
        local=[]
        if do_add or do_pad:
            # PaD's prescribed t selector uses these same-capacity additive fits.
            for t in TS:
                F=np.c_[np.sqrt(t)*e,np.sqrt(1-t)*d]
                local.append(evaluate("additive",{**base,"t":t},F,stage))
                del F
        tbest=min(local,key=config_key)["t"] if local else .5
        jr=None
        if do_joint or do_pad:
            fj,_,_=nystrom(ks["J"],bank.land[:m])
            jr=evaluate("joint",base,fj,stage);del fj
        if do_pad:
            for rho in RHOS:
                if rho==1.:
                    add_existing("PaD",jr,{"t":tbest,"rho":rho})
                    continue
                K=(1-rho)*(tbest*ks["E"]+(1-tbest)*ks["D"])+rho*ks["J"]
                F,_,_=nystrom(K,bank.land[:m])
                evaluate("PaD",{**base,"t":tbest,"rho":rho},F,stage);del K,F
        del ks
        pd.DataFrame(trials).to_csv(out/"all_inner_trials.csv",index=False)
        log("bandwidth_complete",pca=k,we=we,wd=wd,m=m,candidates=counter)

    # Full bounded bandwidth grid at the base capacity.
    for k in PCAS:
      for we in WES:
       for wd in WDS:
        run_bandwidth(k,we,wd,768)
        if args.smoke:
            dump(out/"smoke_complete.json",{"elapsed_seconds":time.time()-start,"candidates":counter,
                                          "max_solver_residual":audit["max_ridge_residual"]})
            return
      for ck in list(cache):
        if ck[0]=="E" and ck[1]==k:del cache[ck]
    low=list(records);promotion={}
    for k in PCAS:
      for fam in ["additive","joint","PaD"]:
        eligible=[r for r in low if r["family"]==fam and r.get("pca")==k and r.get("m")==768]
        picked=[];seen=set()
        for r in sorted(eligible,key=config_key):
            pair=(r["we"],r["wd"])
            if pair not in seen:picked.append(pair);seen.add(pair)
            if len(picked)==3:break
        promotion[f"{fam}_PC{k}"]=[list(x) for x in picked]
    dump(out/"capacity_promotions.json",promotion)
    cache.clear();gc.collect()
    # Union evaluation is fixed in advance: every promoted bandwidth is evaluated
    # for all three families, giving the additive comparator at least this budget.
    for k in PCAS:
        union=sorted(set(tuple(x) for fam in ["additive","joint","PaD"] for x in promotion[f"{fam}_PC{k}"]))
        for we,wd in union:run_bandwidth(k,we,wd,1536)
        # All source-specific bandwidths are included irrespective of promotions.
        for we in WES:
            ks,_=bank.components(k,we,1.,1536)
            if not any(r["family"]=="E_only" and r.get("pca")==k and r.get("we")==we and r.get("m")==1536 for r in records):
                evaluate("E_only",dict(pca=k,we=we,wd=1.,m=1536),
                         src_feature(("E",k,we,1536),ks["E"],1536),"landmarks_1536")
            del ks
        for ck in list(cache):
            if ck[0]=="E" and ck[1]==k:del cache[ck]
    for wd in WDS:
        if not any(r["family"]=="D_RBF" and r.get("wd")==wd and r.get("m")==1536 for r in records):
            ks,_=bank.components(32,.1,wd,1536)
            evaluate("D_RBF",dict(pca=32,we=.1,wd=wd,m=1536),
                     src_feature(("D",wd,1536),ks["D"],1536),"landmarks_1536")
            del ks
    selected={}
    for fam in ["natural","calibrated_natural","D_HGB","D_RBF","E_only","additive","joint","PaD"]:
        selected[fam]=min([r for r in records if r["family"]==fam],key=config_key)
    for k in PCAS:
      for fam in ["additive","joint","PaD"]:
        selected[f"{fam}_PC{k}"]=min([r for r in records if r["family"]==fam and r.get("pca")==k],key=config_key)
    dump(out/"selected_configs.json",selected)
    pd.DataFrame(trials).to_csv(out/"all_inner_trials.csv",index=False)
    pd.DataFrame(records).to_csv(out/"candidate_best_alphas.csv",index=False)
    log("selection_complete",selected={k:{z:v.get(z) for z in ["pca","we","wd","m","alpha","dev_mse"]} for k,v in selected.items()})
    # Discard ALL inner-fitted maps; final preprocessing and landmarks are refit.
    del bank,cache;gc.collect()
    final=FeatureBank(ROOT/"data",rows,fit,rep,seed=spec["landmark_seed"])
    dump(out/"outer_train_preprocessing_audit.json",final.audit)
    objects={};preds={};fitted={}
    for model,cfg in selected.items():
        cid=cfg["candidate_id"];fam=cfg["family"]
        if cid in fitted:
            preds[model],objects[model]=fitted[cid]
            continue
        if fam=="natural":p=nat;obj={"cfg":cfg}
        elif fam=="calibrated_natural":
            lm=LinearRegression().fit(nat[fit,None],y[fit]);p=lm.predict(nat[:,None]);obj={"cfg":cfg,"estimator":lm}
        elif fam=="D_HGB":
            keep=["max_leaf_nodes","l2_regularization","max_iter","learning_rate","min_samples_leaf","early_stopping","random_state"]
            est=HistGradientBoostingRegressor(**{k:cfg[k] for k in keep}).fit(draw[fit],y[fit])
            p=est.predict(draw);obj={"cfg":cfg,"estimator":est}
        else:
            p,obj=fit_kernel_model(final,cfg,y,fit)
        preds[model]=p;objects[model]=obj;fitted[cid]=(p,obj)
        log("refit_complete",model=model)
    # Save the complete final preprocessing and landmark-form estimators.
    bundle={"row_ids":rows.row_id.to_numpy(),"fit_indices":fit,"rep":rep,
            "seed":spec["landmark_seed"],"preprocessing":final.state,"models":objects}
    with (out/"fitted_models.pkl").open("wb") as f:pickle.dump(bundle,f,protocol=5)
    records_out=[]
    for model,p in preds.items():
        r=rows.iloc[te][["row_id","pair_id","hgnc_a","hgnc_b","gene_a","gene_b","group"]].copy()
        r["split"]=name;r["repeat"]=spec["repeat"];r["fold"]=spec["fold"];r["kind"]=spec["kind"]
        r["input_rep"]=rep;r["target_rep"]=target;r["model"]=model;r["prediction"]=p[te]
        records_out.append(r)
    predframe=pd.concat(records_out,ignore_index=True)
    predframe.to_csv(out/"outer_predictions.csv",index=False)
    # Predictor replay and swapped orientation audit without any outer answers.
    for model in ["additive","joint","PaD"]:
        p0=replay_kernel_model(final,objects[model])
        ps=replay_kernel_model(final,objects[model],swap_query=True)
        err=float(np.max(abs(p0-preds[model])));sw=float(np.max(abs(p0-ps)))
        audit["swap_errors"].append({"model":model,"replay_max_abs":err,"swap_max_abs":sw})
        if err>2e-7 or sw>2e-7:raise RuntimeError(("prediction_replay_or_swap",model,err,sw))
    audit["final_model_numerics"]={
        model:{"solver_relative_residual":obj.get("solver_residual"),
               "basis_to_landmark_prediction_max_abs":obj.get("basis_to_landmark_replay_max_abs")}
        for model,obj in objects.items() if "solver_residual" in obj}
    audit["elapsed_seconds"]=time.time()-start
    audit["predictions_sha256"]=sha(out/"outer_predictions.csv")
    audit["fitted_models_sha256"]=sha(out/"fitted_models.pkl")
    audit["all_inner_trials_sha256"]=sha(out/"all_inner_trials.csv")
    audit["selected_configs_sha256"]=sha(out/"selected_configs.json")
    audit["n_candidates"]=counter;audit["n_alpha_trials"]=len(trials)
    dump(out/"completion.json",audit)
    log("job_complete",n_predictions=len(predframe))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--split",required=True);p.add_argument("--rep",type=int,choices=[1,2],required=True)
    p.add_argument("--threads",type=int,default=2);p.add_argument("--smoke",action="store_true")
    p.add_argument("--force",action="store_true")
    a=p.parse_args()
    with threadpool_limits(limits=a.threads):main(a)
