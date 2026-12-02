"""Shared, publication-sized style for the six audited main figures."""
from pathlib import Path
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
INK = '#20343D'
MUTED = '#5D6F78'
TEAL = '#007C78'
PLUM = '#7862A5'
RUST = '#C56A45'
BLUE = '#3D7DA7'
GOLD = '#B68C2A'
RULE = '#D8E2E5'
GRID = '#E7ECEF'
PALE = '#F4F7F8'
PALE_TEAL = '#E7F3F1'
PALE_PLUM = '#EFEDF6'
PALE_RUST = '#FBF0E9'
os.environ.setdefault('SOURCE_DATE_EPOCH', '1796169600')
PDF_METADATA = {'Creator': 'JIPM figure audit', 'CreationDate': None, 'ModDate': None}

def setup():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 9.2,
        'text.color': INK, 'axes.labelcolor': INK,
        'axes.edgecolor': MUTED, 'axes.labelsize': 9.1,
        'axes.linewidth': .65, 'axes.titlesize': 10,
        'xtick.color': MUTED, 'ytick.color': INK,
        'xtick.labelsize': 8.5, 'ytick.labelsize': 8.6,
        'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
        'mathtext.fontset': 'dejavusans', 'pdf.fonttype': 42,
        'ps.fonttype': 42, 'svg.fonttype': 'none',
        'svg.hashsalt': 'jipm-v51-audited-figures-20261202',
        'axes.spines.top': False, 'axes.spines.right': False,
        'savefig.facecolor': 'white', 'figure.facecolor': 'white',
    })

def new_figure(height):
    setup()
    return plt.figure(figsize=(7.2, height), facecolor='white')

def panel_label(fig, x, y, letter, title, fontsize=10.1):
    fig.text(x, y, letter, fontsize=12, weight='bold', va='top', color=INK)
    fig.text(x+.037, y-.002, title, fontsize=fontsize, weight='bold', va='top', color=INK)

def clean_axes(ax, grid='x'):
    for side in ['top','right']:
        ax.spines[side].set_visible(False)
    ax.set_axisbelow(True)
    if grid in ('x','y','both'):
        ax.grid(axis=grid, color=GRID, linewidth=.6)

def separator(fig, y, x0=.035, x1=.965):
    fig.add_artist(Line2D([x0,x1],[y,y],transform=fig.transFigure,color=RULE,lw=.7))

def save_figure(fig, out, number, title):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    target=out/f'Fig{number}'
    fig.savefig(target.with_suffix('.pdf'), metadata={**PDF_METADATA, 'Title':title})
    fig.savefig(target.with_suffix('.svg'), metadata={'Title':title,'Date':None})
    fig.savefig(target.with_suffix('.png'), dpi=300)
    plt.close(fig)

setup()
