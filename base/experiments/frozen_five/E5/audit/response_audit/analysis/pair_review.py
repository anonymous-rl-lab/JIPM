"""Build the signed-to-gene Hsp12 pair ledger and audit the measured switch calls."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import pandas as pd

KEY = ["a","b"]
OUTCOMES = ["rate","duration"]
ARMS = {"原99":"reference","既有保护网络":"replayed","本轮共享修正":"new"}
ROOT = Path(__file__).resolve().parents[1]

def assemble(old, new, out):
    x = pd.read_csv(old).rename(columns={f"{t}_score":f"replayed_{t}" for t in OUTCOMES} |
                                      {f"baseline_{t}_score":f"reference_{t}" for t in OUTCOMES})
    f = pd.read_csv(new)
    cols = ["rate_score","duration_score"]
    if f.duplicated(KEY).any():
        raise ValueError("Unique fold predictions are required")
    x=x.merge(f[KEY+cols].rename(columns={t+"_score":"new_"+t for t in OUTCOMES}),
              on=KEY,validate="one_to_one",how="outer",indicator=True)
    assert x._merge.eq("both").all() and len(x)==144
    y=x[["rate_y","duration_y"]].to_numpy()
    assert set(np.unique(y))=={-1,1}
    change=y[:,0]!=y[:,1]
    a,b=x.a_name,x.b_name
    output = pd.DataFrame({"基因A":a,"基因B":b,"A系统编号":x.a,"B系统编号":x.b,
                           "历史分组":x.historical_partition,"实测类别":np.where(change,"换向","同向")})
    def parent(v):
        return np.where(v>1e-10,a,np.where(v< -1e-10,b,"平局"))
    output["实测速率更像"]=parent(y[:,0]); output["实测时长更像"]=parent(y[:,1])
    correctness = {}
    counts = []
    for name,code in ARMS.items():
        pred=x[[f'{code}_{t}' for t in OUTCOMES]].to_numpy()
        assert np.isfinite(pred).all()
        right=(pred*y>1e-10).all(axis=1)
        correctness[code]=right
        output[f"{name}速率预测"]=parent(pred[:,0])
        output[f"{name}时长预测"]=parent(pred[:,1])
        output[f"{name}两端均对"]=right.astype(int)
        for j,term in enumerate(("速率分差","时长分差")):
            output[f"{name}{term}"]=pred[:,j]
        ref=correctness["reference"]
        delta=right.astype(int)-ref.astype(int)
        if code!='reference':
            output[f"{name}相对原99"]=np.where(delta>0,"修对",np.where(delta<0,"改错",np.where(ref,"保住原正确","两者均错")))
        for part,mask in [("全部",np.ones(len(x),bool)),("真实换向",change),("真实同向",~change)]:
            counts.append({"模型":name,"面板":part,"总数":sum(mask),"双端均对":sum(right&mask),
                          "原99正确":sum(ref&mask),"保住原对":sum(ref&right&mask),
                          "修对":sum((delta>0)&mask),"改错":sum((delta<0)&mask),
                          "两者均错":sum((~right)&(~ref)&mask)})
    out.mkdir(parents=True,exist_ok=True)
    output.to_csv(out/"PaD_Hsp12_144_pairs.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(counts).to_csv(out/"Hsp12_blind_summary.csv",index=False,encoding="utf-8-sig")
    return output

if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('--old',type=Path,default=ROOT/'hsp_blind/results/pair_ledger.csv')
    ap.add_argument('--new',type=Path,required=True)
    ap.add_argument('--out',type=Path,default=ROOT/'analysis/results')
    cfg=ap.parse_args()
    assemble(cfg.old,cfg.new,cfg.out)
