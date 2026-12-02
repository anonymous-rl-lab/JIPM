"""Render SI Figure S7 using the component plot and style in the manuscript source."""
import sys
from pathlib import Path
import matplotlib as mpl

if __name__ == '__main__':
    sys.path.insert(0, sys.argv[1])
    from draw_figures import attribution, INK, MUTED
    mpl.rcdefaults()
    with mpl.rc_context({'font.family':'DejaVu Sans','font.size':8.4,
                         'pdf.fonttype':42,'text.color':INK, 'axes.labelcolor':INK,
                         'axes.edgecolor':MUTED,'axes.linewidth':.65,
                         'xtick.color':MUTED,'ytick.color':INK,'mathtext.fontset':'dejavusans'}):
        attribution(Path(sys.argv[2]))
