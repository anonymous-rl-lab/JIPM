"""Audited Figures 1–2, drawn from archived sources without fitting or rescoring."""
from pathlib import Path
import argparse
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from figure_style import (HERE, ROOT, INK, MUTED, TEAL, PLUM, RUST, BLUE,
                          RULE, GRID, PALE, PALE_TEAL, PALE_PLUM,
                          new_figure, panel_label, separator, clean_axes, save_figure)

SOURCE = HERE.parent / 'Figures1-3' / 'source'

def read(name):
    return pd.read_csv(SOURCE / (name + '.csv'))

def scientific_checks():
    examples = read('exchange_example')
    sums = (examples.P_1 * examples.D_1 + examples.P_2 * examples.D_2).astype(int)
    assert sums.tolist() == [2, 2, -2]
    risk = read('population_risks').set_index('scenario').loc['B1']
    assert np.isclose(risk.additive_risk_floor, (risk.p_bayes + risk.joint_bayes) / 2)
    fits = read('formal_models').query("scenario == 'B1' and family == 'joint'")
    assert len(fits) == 9 and fits.groupby('level').size().eq(3).all()
    assert fits.n.eq(4096).all() and set(fits.seed) == {17, 29, 43}
    correction = math.sqrt(math.log(2 * 30 / .05) / (2 * 4096))
    assert np.allclose(fits.errors / fits.n + correction, fits.joint_B1_certified_upper, rtol=0, atol=1e-12)
    expanded = read('Dplus_error_counts').groupby('model')[['wrong', 'n']].sum()
    assert expanded.n.eq(12288).all()
    assert expanded.wrong.to_dict() == {'D_A_match': 3762, 'D_joint': 725, 'Dplus_A_match': 0, 'Dplus_joint': 0}
    measured = read('jonikas_representation').set_index('model')
    assert measured.ordered_records.eq(168).all() and measured.positive_records.eq(21).all()
    assert np.allclose(measured.loc['Matched additive', ['original_full_score_auroc', 'expanded_full_score_auroc']], [.827664, .585358], rtol=0, atol=1e-12)
    assert np.allclose(measured.loc['JIPM', ['original_full_score_auroc', 'expanded_full_score_auroc']], [.881114, .866213], rtol=0, atol=1e-12)
    return {'matched_product_sums': sums.tolist(),
            'population_risks': {k: float(risk[k]) for k in ['p_bayes', 'additive_risk_floor', 'joint_bayes']},
            'finite_fits': fits[['seed', 'level', 'n', 'errors', 'joint_B1_certified_upper']].to_dict(orient='records'),
            'risk_correction': correction,
            'minimum_certified_gap_pp': float((risk.additive_risk_floor - fits.joint_B1_certified_upper.max()) * 100),
            'representation_errors': expanded.wrong.to_dict(),
            'representation_n_per_model': 12288,
            'jonikas': measured.reset_index().to_dict(orient='records')}

def canvas(fig):
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis('off')
    return ax

def box(ax, x, y, w, h, face=PALE, edge=RULE, radius=.008, lw=.7):
    patch = FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={radius}',
                          facecolor=face, edgecolor=edge, linewidth=lw)
    ax.add_patch(patch)
    return patch

def arrow(ax, start, end, color=MUTED, style='-|>', lw=.9):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=9,
                               linewidth=lw, color=color, shrinkA=2, shrinkB=2))

def parent_chip(ax, x, y, w, h, parent, value):
    color, pale = (TEAL, PALE_TEAL) if parent == 'A' else (PLUM, PALE_PLUM)
    box(ax, x, y, w, h, pale, color, radius=.006, lw=.7)
    ax.text(x + .015, y + h/2, parent, ha='left', va='center', fontsize=9.2, weight='bold', color=color)
    ax.text(x + w - .012, y + h/2, f'{value:+d}'.replace('-', '−'), ha='right', va='center', fontsize=9.2)

def figure1(out):
    checks = scientific_checks()
    examples = read('exchange_example')
    fig = new_figure(5.8)
    ax = canvas(fig)
    panel_label(fig, .035, .978, 'a', 'Parent correspondence carries information')
    fig.text(.072, .930, 'The same RNA and phenotype values can be linked to different parents.', fontsize=9.0, color=MUTED)
    titles = ['Recorded links', 'Both records exchanged', 'RNA exchanged alone']
    for idx, (x, row, title) in enumerate(zip([.045, .365, .685], examples.itertuples(), titles)):
        width = .270
        box(ax, x, .703, width, .196, 'white', RULE, radius=.009)
        ax.text(x + width/2, .878, title, ha='center', va='center', fontsize=9.2, weight='bold')
        # The two labels identify the parent from which each measurement originated.
        p_names = ['B', 'A'] if idx in (1, 2) else ['A', 'B']
        d_names = ['B', 'A'] if idx == 1 else ['A', 'B']
        for j, xx in enumerate([x + .092, x + .183]):
            col = RUST if idx == 2 else RULE
            ax.plot([xx+.037, xx+.037], [.795, .829], color=col, linewidth=1.25,
                    linestyle=(0, (2, 2)) if idx == 2 else '-')
            parent_chip(ax, xx, .829, .074, .035, p_names[j], int(getattr(row, f'P_{j+1}')))
            parent_chip(ax, xx, .760, .074, .035, d_names[j], int(getattr(row, f'D_{j+1}')))
        ax.text(x+.014, .8465, 'RNA', va='center', fontsize=8.4, color=MUTED)
        ax.text(x+.014, .7775, 'Function', va='center', fontsize=8.4, color=MUTED)
        ax.text(x+.014, .723, 'Product sum', va='center', fontsize=8.4, color=MUTED)
        ax.text(x+width-.013, .723, f'{checks["matched_product_sums"][idx]:+d}'.replace('-', '−'),
                ha='right', va='center', fontsize=11, weight='bold', color=RUST if idx == 2 else TEAL)
    separator(fig, .682)

    panel_label(fig, .035, .658, 'b', 'Averaging preserves different cross-source terms')
    ax.text(.255, .612, 'Synchronous parent exchange', ha='center', fontsize=9.2, weight='bold', color=TEAL)
    ax.text(.755, .612, 'Independent source exchanges', ha='center', fontsize=9.2, weight='bold', color=PLUM)
    # Rows: f and f_tau; columns: g and g_tau. Joint exchange averages two diagonal
    # states; independent exchanges average all four, not a single swapped state.
    w, h, y0 = .064, .067, .438
    for x0, mode, color, pale in [(.114, 'sync', TEAL, PALE_TEAL), (.614, 'ind', PLUM, PALE_PLUM)]:
        for col, label in enumerate([r'$g$', r'$g_\tau$']):
            ax.text(x0+(col+.5)*w, y0+2*h+.011, label, ha='center', va='bottom', fontsize=10)
        for rowidx, label in enumerate([r'$f$', r'$f_\tau$']):
            y = y0+(1-rowidx)*h
            ax.text(x0-.012, y+h/2, label, ha='right', va='center', fontsize=10)
            for col in range(2):
                selected = mode == 'ind' or rowidx == col
                ax.add_patch(Rectangle((x0+col*w, y), w, h, facecolor=pale if selected else 'white', edgecolor=RULE, linewidth=.8))
                if selected:
                    product = [[r'$fg$', r'$fg_\tau$'], [r'$f_\tau g$', r'$f_\tau g_\tau$']][rowidx][col]
                    ax.text(x0+(col+.5)*w, y+h/2, product, ha='center', va='center', fontsize=9.3, color=color)
        ax.text(x0+.235, .536, 'Mean of 2 states' if mode == 'sync' else 'Mean of 4 states',
                ha='center', va='center', fontsize=9.0, weight='bold', color=color)
        ax.text(x0+.235, .499, 'weight ½ each' if mode == 'sync' else 'weight ¼ each',
                ha='center', va='center', fontsize=8.6, color=MUTED)
    ax.plot([.5, .5], [.362, .616], color=RULE, linewidth=.7)
    ax.text(.255, .410, r'$\frac{1}{2}(fg+f_\tau g_\tau)=f_e g_e+f_o g_o$', ha='center', va='center', fontsize=10.2, color=TEAL)
    ax.text(.755, .410, r'$\frac{1}{4}(f+f_\tau)(g+g_\tau)=f_e g_e$', ha='center', va='center', fontsize=10.2, color=PLUM)
    ax.text(.5, .361, r'Directional component:  $(fg)_o=f_o g_e+f_e g_o$', ha='center', va='center', fontsize=9.2)
    ax.text(.5, .327, r'Fixed reference; $f_\tau$ and $g_\tau$ reverse the query order in the indicated source.',
            ha='center', va='center', fontsize=8.4, color=MUTED)
    separator(fig, .302)

    panel_label(fig, .035, .278, 'c', 'Enforce the target’s exchange rule at the right stage')
    box(ax, .045, .092, .178, .126, PALE_TEAL, RULE)
    ax.text(.134, .155, 'Source similarities\nand joint product', ha='center', va='center', fontsize=9.0, linespacing=1.4)
    for yy, labels in [(.207, ['Fit full score', 'Extract odd margin', 'Pathway order']),
                       (.103, ['Average raw kernel', 'Normalize, then fit', 'Unordered response'])]:
        for xx, label in zip([.285, .530, .775], labels):
            box(ax, xx, yy-.032, .180, .064, PALE if xx < .77 else PALE_TEAL, RULE)
            ax.text(xx+.090, yy, label, ha='center', va='center', fontsize=8.6)
        arrow(ax, (.223, .178 if yy > .15 else .132), (.285, yy))
        arrow(ax, (.465, yy), (.530, yy))
        arrow(ax, (.710, yy), (.775, yy))
    ax.text(.620, .044, 'Direction is extracted after fitting; unordered kernels are averaged before fitting.',
            ha='center', va='center', fontsize=8.4, color=MUTED)
    save_figure(fig, out, 1, 'Parent correspondence, source averaging and target exchange')


def representation_legend(fig, x, y):
    handles = [Line2D([], [], marker='o', color='none', markerfacecolor=INK, markeredgecolor=INK, markersize=4.6, label=r'Original $D$'),
               Line2D([], [], marker='o', color='none', markerfacecolor='white', markeredgecolor=INK, markersize=4.6, label=r'Expanded $D^+$')]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(x, y), frameon=False,
               ncol=2, handlelength=1.0, handletextpad=.65, columnspacing=1.8, borderaxespad=0, fontsize=8.5)


def figure2(out):
    checks = scientific_checks()
    fig = new_figure(5.8)
    panel_label(fig, .035, .978, 'a', 'Population optimum in B1')
    panel_label(fig, .525, .978, 'b', 'Nine finite joint learners')
    fig.text(.072, .930, 'Analytic risks under balanced exchange', fontsize=8.6, color=MUTED)
    fig.text(.562, .930, '95% simultaneous coverage; family of 30', fontsize=8.6, color=MUTED)
    risk = read('population_risks').set_index('scenario').loc['B1']
    values = np.array([risk.p_bayes, risk.additive_risk_floor, risk.joint_bayes]) * 100
    ax = fig.add_axes([.166, .637, .272, .238])
    clean_axes(ax, grid='x')
    for y, val, color in zip([2, 1, 0], values, [MUTED, PLUM, TEAL]):
        ax.barh(y, val, height=.45, color=color)
        ax.text(val+.65, y, f'{val:.2f}', va='center', ha='left', fontsize=9.0, color=color, weight='bold')
    ax.set(yticks=[2, 1, 0], yticklabels=['First source', 'Additive', 'Joint'],
           xlim=(0, 37), xticks=[0, 10, 20, 30], ylim=(-.53, 2.53))
    ax.spines['left'].set_visible(False); ax.tick_params(axis='y', length=0)
    ax.set_xlabel('Optimal classification risk (%)', labelpad=5)
    fig.text(.255, .548, 'Additive recovers half the available reduction', ha='center', fontsize=8.6, color=MUTED)
    fig.text(.255, .520, f'{(values[0]-values[1]):.2f} pp of {values[0]-values[2]:.2f} pp', ha='center', fontsize=9.0, color=PLUM, weight='bold')

    handles = [Line2D([], [], marker='o', color='none', markerfacecolor='white', markeredgecolor=TEAL, markersize=4.5, label='Test risk'),
               Line2D([], [], marker='o', color='none', markerfacecolor=TEAL, markeredgecolor=TEAL, markersize=4.5, label='Risk upper bound')]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.565, .900), frameon=False,
               ncol=2, handletextpad=.4, columnspacing=1, borderaxespad=0, fontsize=8.4)
    ax = fig.add_axes([.625, .637, .322, .238])
    clean_axes(ax, grid='y')
    floor = values[1]
    ax.axhline(floor, color=PLUM, linestyle=(0, (4, 2)), linewidth=1.0)
    ax.text(-.43, floor+.55, f'Additive floor: {floor:.2f}%', color=PLUM, fontsize=8.5)
    fits = read('formal_models').query("scenario == 'B1' and family == 'joint'")
    for i, key in enumerate(['ideal', 'noise1', 'noise2']):
        group = fits[fits.level.eq(key)].sort_values('seed')
        x = i + np.array([-.17, 0, .17])
        empirical = group.errors / group.n * 100
        bound = group.joint_B1_certified_upper * 100
        ax.vlines(x, empirical, bound, color=TEAL, linewidth=1.1)
        ax.scatter(x, empirical, s=24, facecolors='white', edgecolors=TEAL, linewidths=1, zorder=3)
        ax.scatter(x, bound, s=24, facecolors=TEAL, edgecolors=TEAL, linewidths=.7, zorder=3)
    upper = fits.joint_B1_certified_upper.max() * 100
    ax.annotate('', (2.68, floor), (2.68, upper), arrowprops={'arrowstyle': '<->', 'color': INK, 'lw': .85})
    ax.text(.90, 13.4, f'{checks["minimum_certified_gap_pp"]:.2f} pp', ha='center', fontsize=10, weight='bold', color=TEAL)
    ax.text(.90, 11.8, 'certified separation', ha='center', fontsize=8.5, color=MUTED)
    ax.set(xlim=(-.52, 2.98), ylim=(0, 19), yticks=[0, 5, 10, 15],
           xticks=[0, 1, 2], xticklabels=['None', '0.3%', '1%'])
    ax.set_ylabel('Classification risk (%)', labelpad=4)
    ax.set_xlabel('Added raw noise (RMS)', labelpad=5)
    fig.text(.757, .548, '4,096 independent test instances per fit', ha='center', fontsize=8.6, color=MUTED)
    fig.text(.757, .520, f'Largest risk upper bound: {upper:.2f}%', ha='center', fontsize=9.0, weight='bold', color=TEAL)
    separator(fig, .491)

    panel_label(fig, .035, .468, 'c', 'Restoring directional descriptors')
    panel_label(fig, .525, .468, 'd', 'Measured Jonikas phenotypes')
    fig.text(.072, .422, 'Separate simulation; 3 seeds, 12,288 tests', fontsize=8.6, color=MUTED)
    fig.text(.562, .422, '168 ordered records; 21 reference positives', fontsize=8.6, color=MUTED)
    representation_legend(fig, .075, .388)
    representation_legend(fig, .565, .388)
    ax = fig.add_axes([.166, .117, .286, .200])
    clean_axes(ax, grid='x')
    counts = read('Dplus_error_counts').groupby('model').wrong.sum()
    for y, color, key in [(1, PLUM, 'A_match'), (0, TEAL, 'joint')]:
        old, new = int(counts[f'D_{key}']), int(counts[f'Dplus_{key}'])
        ax.plot([new, old], [y, y], color=color, linewidth=1.5)
        ax.scatter(old, y, s=33, color=color, zorder=3)
        ax.scatter(new, y, s=33, edgecolors=color, facecolors='white', linewidths=1.2, zorder=4)
        ax.text(old, y+.22, f'{old:,}', ha='center', va='bottom', fontsize=9.0, color=color, weight='bold')
        ax.text(new, y+.22, '0', ha='center', va='bottom', fontsize=9.2, color=color, weight='bold')
    ax.set(xlim=(-250, 4250), xticks=[0, 2000, 4000], xticklabels=['0', '2,000', '4,000'],
           yticks=[1, 0], yticklabels=['Additive', 'Joint'], ylim=(-.60, 1.65))
    ax.set_xlabel('Number of test errors', labelpad=5)
    ax.spines['left'].set_visible(False); ax.tick_params(axis='y', length=0)

    ax = fig.add_axes([.645, .117, .300, .200])
    clean_axes(ax, grid='x')
    for y, row in zip([1, 0], read('jonikas_representation').itertuples()):
        color = PLUM if y else TEAL
        old, new = row.original_full_score_auroc, row.expanded_full_score_auroc
        ax.plot([new, old], [y, y], color=color, linewidth=1.5)
        ax.scatter(old, y, s=33, color=color, zorder=3)
        ax.scatter(new, y, s=33, edgecolors=color, facecolors='white', linewidths=1.2, zorder=4)
        if y:
            for x, value in [(old, old), (new, new)]:
                ax.text(x, y+.22, f'{value:.4f}', ha='center', va='bottom', fontsize=9.0, color=color)
        else:
            ax.annotate(f'{old:.4f}', (old, y), xytext=(0, 8), textcoords='offset points', ha='center', va='bottom', fontsize=9.0, color=color)
            ax.annotate(f'{new:.4f}', (new, y), xytext=(-3, -11), textcoords='offset points', ha='right', va='top', fontsize=9.0, color=color)
    ax.set(xlim=(.54, .96), xticks=[.6, .7, .8, .9], yticks=[1, 0], yticklabels=['Additive', 'JIPM'], ylim=(-.60, 1.65))
    ax.set_xlabel('Full-score AUROC', labelpad=5)
    ax.spines['left'].set_visible(False); ax.tick_params(axis='y', length=0)
    save_figure(fig, out, 2, 'Population limits, finite-sample certificates and representation comparisons')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    figure1(args.output)
    figure2(args.output)
