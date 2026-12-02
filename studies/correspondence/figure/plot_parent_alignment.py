"""Render overall effects from the scored ATR and PARPi summaries. No fitting or evaluation labels."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

GROUPS = ("ATR inhibitor", "PARP inhibitor, 2022", "PARP inhibitor, 2023")
ROWS = (6.75, 5.86, 3.83, 2.94, 0.91, 0.02)
HEADERS = (7.63, 4.71, 1.79)
YEARS = (2022, 2023)
BLUE, GREEN, BLACK, GRAY = "#255E86", "#087768", "#172B37", "#4B5961"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def chart_data(atr_path, parpi_path):
    atr = pd.read_csv(atr_path, float_precision="round_trip").query("scope=='all'").copy()
    atr["experiment"] = GROUPS[0]
    atr = atr.rename(columns=dict(n_pairs="pairs",sync_mse="mse_sync", independent_mse="mse_independent",
                                  pct="gain_pct",pct_lo="low_pct",pct_hi="high_pct"))
    parpi = pd.read_csv(parpi_path, float_precision="round_trip")
    assert set(parpi.year) == set(YEARS)
    parpi["experiment"] = parpi.year.map({2022:GROUPS[1],2023:GROUPS[2]})
    parpi = parpi.rename(columns=dict(n="pairs",all_mse_sync="mse_sync",all_mse_ind="mse_independent",
                                      all_relative_gain_pct="gain_pct",all_relative_gain_pct_lo="low_pct",
                                      all_relative_gain_pct_hi="high_pct"))
    cols = ["experiment","input_rep","target_rep","pairs","mse_sync","mse_independent","gain_pct","low_pct","high_pct"]
    data = pd.concat([atr[cols],parpi[cols]], ignore_index=True).sort_values(["experiment","input_rep"]).reset_index(drop=True)
    expected = [(g,d,3-d,n) for g,n in zip(GROUPS,(15750,6486,6258)) for d in (1,2)]
    actual = list(data[["experiment","input_rep","target_rep","pairs"]].itertuples(index=False,name=None))
    assert actual==expected,(actual,expected)
    assert np.isfinite(data[cols[1:]].to_numpy(float)).all()
    assert ((data.low_pct <= data.gain_pct) & (data.gain_pct <= data.high_pct)).all()
    ratio = 100.*(1.-data.mse_sync/data.mse_independent)
    max_err = float((ratio-data.gain_pct).abs().max())
    assert max_err<1e-10,max_err
    return data,max_err


def tick_step(values):
    rough = max(1e-7,max(abs(v) for v in values))/2.
    unit = 10**math.floor(math.log10(rough))
    return next(v*unit for v in (1.,2.,2.5,4.,5.,10.) if v*unit>=rough)


def signed(value):
    return f"{value:+.2f}".replace("-","−")


def render(data, out):
    mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"text.color":BLACK,
                         "axes.labelcolor":BLACK,"xtick.color":GRAY,"pdf.fonttype":42,"ps.fonttype":42,
                         "savefig.facecolor":"white"})
    fig = plt.figure(figsize=(7.15,4.12),facecolor="white")
    spec = fig.add_gridspec(1,3,left=.035,right=.974,top=.785,bottom=.214,
                            width_ratios=[1.08,1.43,1.09],wspace=.08)
    textax, plotax, numax = [fig.add_subplot(spec[0,i]) for i in range(3)]
    for ax in (textax,plotax,numax):
        ax.set_ylim(-.52,8.13)
        ax.tick_params(axis='y',left=False,labelleft=False)
        for spine in ax.spines.values():
            spine.set_visible(False)
    for ax in (textax,numax):
        ax.set_xlim(0,1)
        ax.set_axis_off()
    fig.text(.035,.942,"Matching RNA and phenotype to the same parent",fontsize=13.5,
             weight="bold",va="top")
    fig.text(.035,.871,"Held-out double-perturbation responses across replicate directions",
             color=GRAY,fontsize=9.0)
    for ax,x,txt,ha in [(textax,0,"Screen / replicate","left"),(textax,1,"Pairs","right"),
                        (plotax,.5,"MSE reduction (%)","center"),(numax,.99,"Estimate [95% range]","right")]:
        ax.text(x,1.022,txt,transform=ax.transAxes,ha=ha,va="bottom",weight="bold",fontsize=8)
    for ax in (textax,plotax,numax):
        ax.plot([0,1],[1,1],transform=ax.transAxes,color="#BFCAD0",lw=.65,clip_on=False)
    for group, y in zip(GROUPS,HEADERS):
        textax.text(0,y, group,ha="left",va="center",weight="bold",fontsize=8)
    for r,y in zip(data.itertuples(index=False),ROWS):
        colour = BLUE if r.experiment==GROUPS[0] else GREEN
        textax.text(.055,y,f"Rep. {r.input_rep} → {r.target_rep}",ha="left",va="center",fontsize=8.2)
        textax.text(1,y,f"{r.pairs:,}",ha="right",va="center",fontsize=8)
        plotax.plot([r.low_pct,r.high_pct],[y,y],lw=1.7,color=colour,solid_capstyle="round",zorder=2)
        plotax.plot(r.gain_pct,y,marker="o",mec="white",mew=.6,ms=6.0,color=colour,zorder=3)
        numax.text(.99,y,f"{signed(r.gain_pct)}  [{signed(r.low_pct)}, {signed(r.high_pct)}]",
                   ha="right",va="center",fontsize=8.0)
    vals=list(data.low_pct)+list(data.high_pct)
    step=tick_step(vals)
    limit=math.ceil(max(abs(v) for v in vals)/step)*step
    plotax.set_xlim(-limit*1.05,limit*1.05)
    ticks=np.arange(-limit,limit+step*.5,step)
    plotax.set_xticks(ticks, [f"{v:g}".replace("-","−") for v in ticks])
    plotax.tick_params(axis="x",length=3,pad=3,labelsize=7.2,color="#82929B")
    plotax.axvline(0,ls=(0,(2.5,2.3)),lw=.85,color="#60747F",zorder=1)
    plotax.spines["bottom"].set_visible(True)
    plotax.spines["bottom"].set_color("#9AA9B0")
    plotax.spines["bottom"].set_linewidth(.65)
    fig.text(.035,.118,"Positive values favor synchronized parent matching. Negative values favor independent source symmetrization.",
             fontsize=7.1,color=GRAY)
    fig.text(.035,.079,"Ranges contain the central 95% of 2,000 paired gene-node reweightings. Counts are distinct pairs per direction.",
             fontsize=7.1,color=GRAY)
    fig.savefig(out/"JIPM_parent_alignment.pdf",metadata={"Title":"RNA and phenotype parent matching","CreationDate":None,"ModDate":None})
    fig.savefig(out/"JIPM_parent_alignment.png",dpi=320)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atr",type=Path,required=True,help="ATR primary effects.csv")
    parser.add_argument("--parpi",type=Path,required=True,help="PARPi final summary.csv")
    parser.add_argument("--output",type=Path,default=Path(__file__).resolve().parent)
    args=parser.parse_args()
    data,err=chart_data(args.atr,args.parpi)
    args.output.mkdir(parents=True,exist_ok=True)
    dest=args.output/"JIPM_parent_alignment_data.tsv"
    data.to_csv(dest,sep="\t",index=False,float_format="%.17g")
    copy = pd.read_csv(dest,sep="\t",float_precision="round_trip")
    assert (copy.experiment==data.experiment).all()
    assert np.array_equal(copy.drop(columns="experiment").to_numpy(float),data.drop(columns="experiment").to_numpy(float))
    render(copy,args.output)
    audit = {"ATR_effects_sha256":sha(args.atr),"PARPi_summary_sha256":sha(args.parpi),
             "chart_data_sha256":sha(dest),"n_effects":len(data),"gain_ratio_max_abs_difference_pct":err,
             "range_definition":"central 95% descriptive paired gene-node reweighting range",
             "font":"DejaVu Sans, Bitstream Vera Fonts license and DejaVu public-domain changes."}
    (args.output/"figure_checks.json").write_text(json.dumps(audit,indent=2)+"\n")


if __name__=="__main__":
    main()
