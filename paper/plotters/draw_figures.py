"""Rebuild all six audited main figures from retained source records.

No model fitting, prediction rescoring, or uncertainty resampling is performed.
The optional --si-out retains the separate supplementary component display.
"""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd
from figure_style import HERE, ROOT
from figures_1_2 import figure1, figure2
from figures_3_4 import figure3, figure4
from figures_5_6 import figure5, figure6

DATA = HERE.parent / 'Figures4-6' / 'data'
# The optional supplementary chart retains its established palette and sizing.
INK, MUTED, RULE = '#17312e', '#506560', '#c6d5d0'
TEAL, PLUM, RUST = '#00796e', '#76509a', '#ad5137'

def save(fig, path, title_text):
    fig.savefig(path, metadata={'Title': title_text})
    fig.savefig(path.with_suffix('.png'), dpi=170)
    plt.close(fig)

def attribution(out):
    contrasts=pd.read_csv(DATA/'parpi_contrasts.csv')
    means=contrasts[contrasts.direction.eq('mean_two_directions')].set_index(['group','contrast','batch'])
    groups=[('primary_pair_test','full_vs_no_L','Both parents seen: full vs reduced'),
            ('bridge_secondary_only','PaD_vs_full','One parent new: reduced vs full'),
            ('strict_gene_test','PaD_vs_full','Both parents new: reduced vs full')]
    fig=plt.figure(figsize=(6.5,2.8),facecolor='white')
    ax=fig.add_axes([.48,.25,.47,.60]); ax.axvline(0,ls='--',lw=.7,color=MUTED)
    for i,(group,contrast,label) in enumerate(groups):
        for yr,shift,color,marker in [(2022,.13,TEAL,'o'),(2023,-.13,PLUM,'s')]:
            r=means.loc[group,contrast,yr]
            ax.errorbar(r.gain_pct,2-i+shift,xerr=[[r.gain_pct-r.lower_pct],[r.upper_pct-r.gain_pct]],
                fmt=marker,color=color,ms=4.7,lw=1.0,capsize=2)
    ax.set(yticks=[2,1,0],yticklabels=[x[2] for x in groups],ylim=(-.5,2.5),xlim=(-.5,7.1),xticks=[0,2,4,6])
    ax.tick_params(axis='y',length=0,pad=7,labelsize=8.5);ax.grid(axis='x',color=RULE,lw=.5)
    for name in ['left','top','right']:ax.spines[name].set_visible(False)
    ax.set_xlabel('Batch-mean MSE reduction (%)',fontsize=9)
    fig.legend(handles=[Line2D([0],[0],color=TEAL,marker='o',linestyle='none',label='2022'),Line2D([0],[0],color=PLUM,marker='s',linestyle='none',label='2023')],loc='upper center',ncol=2,frameon=False,fontsize=9,bbox_to_anchor=(.69,.98))
    fig.text(.04,.07,'Full: signed rank-two term retained. Reduced: term removed and remaining coefficients refitted.',fontsize=8.2,color=MUTED)
    save(fig,out/'parpi_component_attribution_v50.pdf','Signed rank-two component across parent-coverage conditions')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT/'Manuscript'/'figures')
    parser.add_argument('--si-out', type=Path, default=None,
                        help='Optionally also redraw the existing SI component display')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for make in (figure1, figure2, figure3, figure4, figure5, figure6):
        make(args.out)
    if args.si_out is not None:
        args.si_out.mkdir(parents=True, exist_ok=True)
        with plt.rc_context({'font.family':'DejaVu Sans','font.size':8.4,
                            'pdf.fonttype':42,'text.color':INK,
                            'axes.labelcolor':INK,'axes.edgecolor':MUTED,
                            'axes.linewidth':.65,'xtick.color':MUTED,
                            'ytick.color':INK,'mathtext.fontset':'dejavusans'}):
            attribution(args.si_out)

if __name__ == '__main__':
    main()
