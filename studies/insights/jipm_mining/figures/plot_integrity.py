"""Recreate the model integrity and parent-adjusted error figure from three locked-result CSVs."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

PANELS = ("ATR", "PARPi 2022", "PARPi 2023")
COL = ("#007a72", "#7045a2")
LABEL = ("Repeats 1 → 2", "Repeats 2 → 1")

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for option in ("risk","components","ranges","out"):
        ap.add_argument("--"+option,type=Path,required=True)
    a=ap.parse_args()
    fixed=pd.read_csv(a.risk).rename(columns={"study":"panel"})
    comps=pd.read_csv(a.components)
    ranges=pd.read_csv(a.ranges).query("component=='combination'")
    key=["panel","input_rep"]
    df=fixed.merge(comps,on=key,validate="one_to_one").merge(ranges,on=key,validate="one_to_one")
    assert list(zip(df.panel,df.input_rep))==[(p,r) for p in PANELS for r in (1,2)]
    threshold=100*(df.independent_mse-df.f_mse)/(df.g_mse-df.f_mse)
    eff=100*(1-df.combination_sync/df.combination_ind)
    d_thresh=float((threshold-df.break_even_pct).abs().max())
    d_effect=float((eff-df.reduction_pct).abs().max())
    max_endpoint=float(np.max(np.abs((.9*df.f_mse+.1*df.g_mse)-df.mse_at_10pct)))
    assert max(d_thresh,d_effect,max_endpoint)<1e-8 and (df.nonpositive_denominators==0).all()
    a.out.mkdir(parents=True,exist_ok=True)
    df[key+["pairs","f_mse","g_mse","independent_mse","break_even_pct","break_even_q025","break_even_q975",
           "combination_ind","combination_sync","reduction_pct","pct_lo","pct_hi"]].to_csv(a.out/"figure_data.tsv",index=False,sep="\t")
    (a.out/"figure_checks.json").write_text(json.dumps(dict(break_even_percentage_max_abs_error=d_thresh,
        residual_gain_percentage_max_abs_error=d_effect,known_risk_at_10pct_max_abs_error=max_endpoint,
        source_hashes={x.name:sha(x) for x in (a.risk,a.components,a.ranges)}),indent=2)+"\n")
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"pdf.fonttype":42,
                         "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.7,
                         "axes.edgecolor":"#61706e","axes.labelcolor":"#273331","text.color":"#142521",
                         "xtick.color":"#394e49","ytick.color":"#394e49","xtick.labelsize":8,"ytick.labelsize":8,
                         "savefig.facecolor":"white"})
    fig=plt.figure(figsize=(9.0,6.45))
    top=GridSpec(1,3,figure=fig,left=.115,right=.972,top=.855,bottom=.565,wspace=.19)
    bottom=GridSpec(1,2,figure=fig,left=.18,right=.975,top=.365,bottom=.115,wspace=.36)
    xs=np.linspace(0,8,161)
    for k,study in enumerate(PANELS):
        ax=fig.add_subplot(top[k])
        for rec in df[df.panel.eq(study)].itertuples():
            j=rec.input_rep-1
            ys=100*(((1-xs/100)*rec.f_mse+xs/100*rec.g_mse)/rec.independent_mse-1)
            ax.plot(xs,ys,ls=("-","--")[j],lw=2.0,color=COL[j])
            ax.scatter(rec.break_even_pct,0,s=29,facecolor="white",edgecolor=COL[j],linewidth=1.4,zorder=4,
                       marker=("o","s")[j])
        ax.axhline(0,color="#6e7b77",lw=.8,ls=(0,(2,2)))
        ax.set(title=study,xlim=(0,8),ylim=(-6,12),xticks=[0,2,4,6,8],yticks=[-4,0,4,8,12])
        ax.grid(axis="y",c="#e6ebe8",lw=.6)
        ax.set_axisbelow(True)
        if k==0:
            ax.set_ylabel("Excess MSE over\ninvariant fit (%)",fontsize=9)
        else:
            ax.tick_params(labelleft=False)
    fig.text(.51,.484,"Imposed chance of a test-pair RNA–function mismatch (%)",ha="center",fontsize=9.5)
    fig.text(.023,.949,"a",weight="bold",fontsize=14)
    fig.text(.075,.949,"Loss of accuracy as parent assignments become uncertain",fontsize=13,weight="bold")
    handles=[Line2D([0],[0],color=COL[j],ls=("-","--")[j],lw=2.0,marker=("o","s")[j],
              markerfacecolor="white",label=LABEL[j],markersize=5) for j in range(2)]
    fig.legend(handles=handles,loc="upper right",bbox_to_anchor=(.975,.93),frameon=False,ncol=2,
               fontsize=8,handlelength=2.3,borderaxespad=0)
    fig.text(.023,.415,"b",weight="bold",fontsize=14)
    fig.text(.075,.415,"Break-even mismatch rate",weight="bold",fontsize=12)
    fig.text(.555,.415,"c",weight="bold",fontsize=14)
    fig.text(.60,.415,"Combination-specific gain",weight="bold",fontsize=12)
    ys=np.array([5.55,4.75,3.45,2.65,1.35,.55])
    for panel,(mid,lo,hi) in enumerate([("break_even_pct","break_even_q025","break_even_q975"),
                                         ("reduction_pct","pct_lo","pct_hi")]):
        ax=fig.add_subplot(bottom[panel])
        ax.axvline(0,color="#6e7b77",lw=.8,ls=(0,(2,2)))
        for y,(_,row) in zip(ys,df.iterrows()):
            j=int(row.input_rep)-1
            ax.errorbar(row[mid],y,xerr=np.array([[row[mid]-row[lo]],[row[hi]-row[mid]]]),
                        color=COL[j],marker=("o","s")[j],mec=COL[j],ms=4.9,elinewidth=1.5,capsize=3)
        ax.set_ylim(.12,6.05)
        ax.set_yticks(ys)
        if panel==0:
            ax.set_yticklabels([f"{s}   {r}→{3-r}" for s,r in df[key].itertuples(index=False,name=None)],fontsize=8.5)
        else:
            ax.set_yticklabels([])
        ax.tick_params(axis="y",length=0)
        ax.spines["left"].set_visible(False)
        ax.set_xlim((-1.35,6.8) if panel==0 else (-1.55,3.15))
        ax.set_xticks(np.arange(-1,7) if panel==0 else np.arange(-1,4))
        ax.set_xlabel("Mismatch rate (%)" if panel==0 else "Decrease in residual MSE (%)",fontsize=9)
        for line in (4.1,2.0):
            ax.axhline(line,color="#e6ebe8",lw=.7)
    fig.text(.075,.029,"Ranges show the central 95% of 2,000 paired gene-node reweightings.",fontsize=8,color="#52615c")
    for typ in ("png","pdf"):
        fig.savefig(a.out/("JIPM_correspondence_integrity."+typ),dpi=240)
    plt.close(fig)

if __name__=="__main__":
    main()
