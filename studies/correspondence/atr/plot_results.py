"""Plot the locked ATR overall and conditional contrasts from scored tables."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


def draw(path, out):
    primary=pd.read_csv(path/"primary/effects.csv")
    sensitivity=pd.read_csv(path/"fair/effects.csv")
    moderator=pd.read_csv(path/"primary/moderator_contrast.csv")
    if len(primary)!=6 or len(sensitivity)!=6 or len(moderator)!=2:
        raise ValueError("Expected both directions with complete prespecified strata")
    plt.rcParams.update({"font.size":10,"font.family":"DejaVu Sans","pdf.fonttype":42,
                         "axes.edgecolor":"#6c7981","axes.labelcolor":"#273941",
                         "xtick.color":"#44535b","ytick.color":"#273941"})
    fig,(a,b)=plt.subplots(1,2,figsize=(10.6,4.8),gridspec_kw={"width_ratios":[1,1.15]})
    fig.subplots_adjust(left=.109,right=.975,top=.71,bottom=.25,wspace=.56)
    colors={1:"#12736e",2:"#ab511f"}
    markers={1:"o",2:"s"}
    values=[]
    def point(ax,y,row,metric,rep,scale=1):
        v,lo,hi=np.asarray([row[metric],row[metric+"_lo"],row[metric+"_hi"]])*scale
        ax.hlines(y,lo,hi,linewidth=2,color=colors[rep])
        ax.vlines([lo,hi],y-.035,y+.035,color=colors[rep],linewidth=1.1)
        ax.plot(v,y,markers[rep],color=colors[rep],mec="white",mew=.8,ms=7)
        values.append((ax,lo,hi))
    for rep in (1,2):
        offset=.12 if rep==1 else -.12
        for y,frame in ((1,primary),(0,sensitivity)):
            row=frame[(frame.input_rep==rep)&(frame.scope=="all")].iloc[0]
            point(a,y+offset,row,"pct",rep)
        for y,scope in ((2,"high"),(1,"low")):
            row=primary[(primary.input_rep==rep)&(primary.scope==scope)].iloc[0]
            point(b,y+offset,row,"gain",rep,1000)
        point(b,offset,moderator[moderator.input_rep.eq(rep)].iloc[0],"high_minus_low",rep,1000)
    a.set_yticks([1,0],["Fixed settings","Equal tuning\nbudget"])
    b.set_yticks([2,1,0],["High contrast","Low contrast","High minus low"])
    a.set_ylim(-.55,1.55)
    b.set_ylim(-.55,2.55)
    for ax,label,xlab in ((a,"A   Overall alignment gain","Relative MSE reduction (%)"),
                           (b,"B   Gain by input-based group","Paired reduction in squared error (×10⁻³)")):
        ax.set_title(label,fontsize=13,pad=12,fontweight="bold",loc="left",color="#1d303b")
        ax.set_xlabel(xlab,labelpad=9)
        ax.grid(axis="x",color="#e1e7e9",lw=.75)
        ax.set_axisbelow(True)
        ax.axvline(0,color="#59666b",lw=1.0,ls="--")
        ax.spines[["left","top","right"]].set_visible(False)
        ax.tick_params(axis="y",length=0,pad=7)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        limits=[(lo,hi) for selected,lo,hi in values if selected is ax]
        lo=min(0,min(v[0] for v in limits))
        hi=max(0,max(v[1] for v in limits))
        width=max(hi-lo,1e-12)
        ax.set_xlim(lo-width*.07,hi+width*.06)
    fig.text(.035,.95,"Does keeping the same parent aligned across RNA and function improve ATR prediction?",
             va="top",fontsize=14.1,fontweight="bold",color="#152d37")
    handles=[Line2D([0],[0],ls="",marker=markers[r],color=colors[r],
                    label=f"Input repeat {r} → target repeat {3-r}") for r in (1,2)]
    fig.legend(handles=handles,loc="upper left",bbox_to_anchor=(.026,.882),frameon=False,
               ncol=2,handletextpad=.3,columnspacing=2.1)
    fig.text(.035,.079,"Points compare the synchronized and independently symmetrized product kernels on the same held-out combinations.",fontsize=9,color="#43545a")
    fig.text(.035,.039,"Bars span the central 95% of 2,000 paired gene-node reweightings. Group membership uses only outer-training calibration and input features.",fontsize=9,color="#43545a")
    out.mkdir(parents=True,exist_ok=True)
    fig.savefig(out/"ATR_alignment.png",dpi=220,bbox_inches="tight",pad_inches=.15)
    fig.savefig(out/"ATR_alignment.pdf",bbox_inches="tight",pad_inches=.15)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--analysis",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    draw(args.analysis,args.output)
