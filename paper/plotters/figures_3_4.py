"""Figures 3–4 from archived scores and loss summaries; no fitting or resampling.

The three Fig. 3 panels intentionally describe different operations.  Fig. 4
keeps each archived comparison's own denominator and all reweighting endpoints.
"""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from figure_style import (
    ROOT, INK, MUTED, TEAL, PLUM, RUST, RULE, GRID, PALE, PALE_TEAL,
    new_figure, panel_label, clean_axes, separator, save_figure,
)

YEAST = ROOT / 'SourceData' / 'Figures1-3' / 'source'
DRUG = ROOT / 'SourceData' / 'ATR_v47' / 'data'
REPAIRS = [('ANP1', 'MNN2'), ('ALG6', 'ALG5'), ('ALG12', 'ALG9'), ('ALG6', 'ALG9')]
MODEL_STYLE = [
    ('Additive', 'Additive', PLUM, 's'),
    ('JIPM', 'JIPM', TEAL, 'o'),
    ('Product', 'Product J', RUST, 'D'),
]
DIRECTION_STYLE = [(1, 2, TEAL, 'o'), (2, 1, PLUM, 's')]


def _yeast_data():
    refits = pd.read_csv(YEAST / 'four_refits.csv')
    margins = pd.read_csv(YEAST / 'annotated_margins.csv')
    channels = pd.read_csv(YEAST / 'alg6_alg5_channels.csv')
    full = pd.read_csv(YEAST / 'full_context_metadata.csv')
    return refits, margins, channels, full


def _drug_data():
    atr = pd.read_csv(DRUG / 'atr_summary.csv')
    align = pd.read_csv(DRUG / 'alignment.tsv', sep='\t')
    effects = pd.read_csv(DRUG / 'paired_effects.tsv', sep='\t')
    losses = pd.read_csv(DRUG / 'mapping_mse.tsv', sep='\t')
    return atr, align, effects, losses


def _one(df, **keys):
    mask = np.ones(len(df), dtype=bool)
    for key, value in keys.items():
        mask &= df[key].eq(value).to_numpy()
    selected = df.loc[mask]
    if len(selected) != 1:
        raise ValueError(f'Expected one archived row, got {len(selected)} for {keys}')
    return selected.iloc[0]


def _delta(row):
    return float(row.with_metadata_auc - row.without_metadata_auc)


def numeric_audit():
    """Check displayed identities against the archived rows, without new inference."""
    refits, margins, channels, full = _yeast_data()
    atr, align, effects, losses = _drug_data()
    counts = {name: int((margins[name] > 0).sum()) for name, *_ in MODEL_STYLE}
    assert counts == {'Additive': 16, 'JIPM': 20, 'Product': 21}
    repair = margins.set_index(['a', 'b']).loc[REPAIRS]
    assert list(map(tuple, repair.reset_index()[['a', 'b']].to_numpy())) == REPAIRS
    assert (repair.Additive < 0).all() and (repair.JIPM > 0).all() and (repair.Product > 0).all()
    assert (margins.loc[margins.Additive > 0, 'JIPM'] > 0).all()
    assert int(margins.change.eq('repair').sum()) == 4
    assert np.allclose(channels.expression + channels.phenotype, channels.total, atol=2e-14)
    assert channels.expression.gt(0).all()
    assert np.isclose(channels.phenotype.iloc[0], channels.phenotype.iloc[1], atol=1e-14)
    assert channels.total.iloc[0] < 0 < channels.total.iloc[1]
    assert np.isclose(channels.total.iloc[1], repair.loc[('ALG6', 'ALG5'), 'JIPM'], atol=3e-14)
    did = {}
    for panel in ['All orders', 'Annotated orders']:
        yes = _one(refits, panel=panel, condition='With expression')
        no = _one(refits, panel=panel, condition='Without expression')
        did[panel] = _delta(yes) - _delta(no)
    assert np.isclose(did['All orders'], .18950437317784258, atol=1e-14)
    assert np.isclose(did['Annotated orders'], .14965986394557823, atol=1e-14)
    assert (full.iloc[0].correct_before, full.iloc[0].correct_after) == (20, 21)

    comparisons = []
    for r in atr.itertuples():
        absolute = r.baseline_mse - r.candidate_mse
        assert np.isclose(absolute, r.mse_reduction, atol=2e-15)
        assert np.isclose(100 * absolute / r.baseline_mse, r.reduction_percent, atol=1e-11)
    for r in align.itertuples():
        assert np.isclose(100 * (r.mse_independent-r.mse_sync)/r.mse_independent,
                          r.gain_pct, atol=2e-11)
        assert r.low_pct < r.gain_pct < r.high_pct
        comparisons.append({
            'experiment': r.experiment, 'input_rep': int(r.input_rep),
            'target_rep': int(r.target_rep), 'estimate_percent': float(r.gain_pct),
            'range_percent': [float(r.low_pct), float(r.high_pct)],
        })
    residual = []
    for inp, tgt, _, _ in DIRECTION_STYLE:
        for contrast, mapping in [('correspondence_gain_real', 'real'),
                                  ('correspondence_gain_permutation_mean', 'permutation_mean')]:
            r = _one(effects, coverage='unseen', input_rep=inp, target_rep=tgt,
                     component='combination', contrast=contrast)
            loss = _one(losses, coverage='unseen', input_rep=inp, target_rep=tgt,
                        component='combination', map=mapping)
            absolute = float(loss.mse_independent - loss.mse_synchronous)
            assert np.isclose(absolute, r.estimate, atol=2e-14)
            assert np.isclose(100*absolute/loss.mse_independent,
                              r.relative_reduction_pct, atol=2e-10)
            if mapping == 'permutation_mean':
                subset = losses.loc[
                    losses.coverage.eq('unseen') & losses.input_rep.eq(inp)
                    & losses.target_rep.eq(tgt) & losses.component.eq('combination')
                    & losses['map'].isin([f'perm{i:02}' for i in range(1, 6)])]
                assert len(subset) == 5
                for column in ['mse_independent', 'mse_synchronous']:
                    assert np.isclose(subset[column].mean(), loss[column], atol=2e-14)
            assert r.node_q025 < r.estimate < r.node_q975
            residual.append({
                'input_rep': inp, 'target_rep': tgt, 'mapping': mapping,
                'independent_residual_mse': float(loss.mse_independent),
                'synchronous_residual_mse': float(loss.mse_synchronous),
                'absolute_reduction': float(r.estimate),
                'plot_units_x_1e3': float(r.estimate*1000),
                'range_x_1e3': [float(r.node_q025*1000), float(r.node_q975*1000)],
                'relative_reduction_percent': float(r.relative_reduction_pct),
            })
    return {
        'status': 'PASS', 'new_fits_or_statistics': False,
        'figure3': {'correct_counts_of_21': counts, 'metadata_difference_of_increments': did,
                    'repaired_directions': repair.reset_index().to_dict(orient='records'),
                    'fixed_fit_channels': channels.to_dict(orient='records'),
                    'full_context_metadata': full.to_dict(orient='records')},
        'figure4': {'alignment_comparisons': comparisons,
                    'joint_and_parent_effects': atr.to_dict(orient='records'),
                    'held_out_residual_comparisons': residual,
                    'cross_zero_ranges_retained': [
                        'Niraparib 2022, replicate 1→2', 'Niraparib 2023, replicate 1→2',
                        'RNA replacements, replicate 1→2', 'RNA replacements, replicate 2→1']},
    }


def _line_key(fig, x, y, label, color, marker, *, filled=True, fontsize=9.2):
    fig.add_artist(Line2D([x], [y], transform=fig.transFigure,
                         marker=marker, linestyle='none', markersize=5,
                         markerfacecolor=color if filled else 'white',
                         markeredgecolor=color, markeredgewidth=1.1))
    fig.text(x+.016, y, label, va='center', fontsize=fontsize, color=color)


def figure3(out):
    refits, margins, channels, full = _yeast_data()
    numeric_audit()
    fig = new_figure(5.95)
    panel_label(fig, .025, .976, 'a', 'Refit with different inputs')
    panel_label(fig, .525, .976, 'b', 'Compare rules at fixed inputs')
    fig.text(.062, .920, 'Pure product J · basic phenotype inputs', fontsize=8.4, color=MUTED)
    fig.text(.562, .920, 'Complete inputs · four repaired directions', fontsize=8.4, color=MUTED)
    _line_key(fig, .09, .878, 'With RNA', TEAL, 'o')
    _line_key(fig, .28, .878, 'Without RNA', PLUM, 's')
    for x, (_, label, color, marker) in zip([.555, .705, .825], MODEL_STYLE):
        _line_key(fig, x, .878, label, color, marker, filled=label != 'Product J')

    ax = fig.add_axes([.115, .590, .310, .260])
    clean_axes(ax, 'y')
    for condition, color, marker in [('With expression', TEAL, 'o'), ('Without expression', PLUM, 's')]:
        r = _one(refits, panel='All orders', condition=condition)
        values = [r.without_metadata_auc, r.with_metadata_auc]
        ax.plot([0, 1], values, color=color, lw=1.5, marker=marker, ms=5)
        for x, y, align, shift in [(0, values[0], 'right', -.065), (1, values[1], 'left', .065)]:
            # Offset the two close text labels, preserving every point coordinate.
            label_dy = (.008 if condition == 'With expression' else -.008) if x == 0 else 0
            ax.text(x+shift, y+label_dy, f'{y:.3f}', ha=align, va='center', fontsize=8.8, color=color)
    ax.set(xlim=(-.36, 1.39), ylim=(.605, .91), yticks=[.65, .75, .85],
           xticks=[0, 1], xticklabels=['Without', 'With'])
    ax.set_xlabel('Assay metadata', fontsize=9.2, labelpad=4)
    ax.set_ylabel('Directional AUROC', fontsize=9.2, labelpad=6)
    ax.tick_params(axis='x', labelsize=9.2)

    ax = fig.add_axes([.673, .585, .293, .265])
    clean_axes(ax, 'x')
    for boundary in [.5, 1.5, 2.5]:
        ax.axhline(boundary, color=GRID, lw=.6)
    ax.axvline(0, color=MUTED, lw=.9, zorder=2)
    repaired = margins.set_index(['a', 'b']).loc[REPAIRS]
    for i, (_, row) in enumerate(repaired.iterrows()):
        center = 3-i
        for offset, (column, _, color, marker) in zip([.21, 0, -.21], MODEL_STYLE):
            ax.plot(row[column], center+offset, marker=marker, linestyle='none',
                    color=color, ms=5.3, markeredgewidth=1.1,
                    markerfacecolor='white' if column == 'Product' else color, zorder=4)
    labels = [rf'$\mathit{{{a}}}\!\rightarrow\!\mathit{{{b}}}$' for a, b in REPAIRS]
    ax.set(xlim=(-.28, .31), ylim=(-.50, 3.50), xticks=[-.2, 0, .2],
           yticks=[3, 2, 1, 0], yticklabels=labels)
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y', length=0, pad=6, labelsize=9.2)
    ax.set_xlabel('Annotated-direction margin', fontsize=8.8, labelpad=5)

    did = numeric_audit()['figure3']['metadata_difference_of_increments']
    fig.text(.062, .495, 'Difference in metadata increments', fontsize=9.2, weight='bold')
    fig.text(.062, .460, f'{did["All orders"]:+.4f}  ·  all 168 ordered records', fontsize=9.2, color=TEAL)
    fig.text(.062, .426, f'{did["Annotated orders"]:+.6f}  ·  42 orders of annotated pairs', fontsize=8.4, color=MUTED)
    fig.text(.562, .495, 'Correct of 21 annotated directions', fontsize=9.2, weight='bold')
    for x, (column, label, color, _) in zip([.594, .751, .910], MODEL_STYLE):
        fig.text(x, .456, f'{int((margins[column] > 0).sum())} / 21', ha='center',
                 fontsize=10.0, color=color, weight='bold')
        fig.text(x, .425, label, ha='center', fontsize=8.4, color=color)
    separator(fig, .395)

    panel_label(fig, .025, .375, 'c', 'Replace background in a fixed JIPM fit')
    fig.text(.062, .326, r'$\mathit{ALG6}\rightarrow\mathit{ALG5}$ · coefficients and other term fixed',
             fontsize=9.2, color=MUTED)
    ax = fig.add_axes([.174, .112, .390, .184])
    clean_axes(ax, 'x')
    ax.axvline(0, color=MUTED, lw=.9)
    ref, measured = channels.iloc[0], channels.iloc[1]
    for y, field in [(2, 'expression'), (1, 'phenotype'), (0, 'total')]:
        ax.plot([ref[field], measured[field]], [y, y], color=MUTED, lw=1.2, zorder=2)
        ax.plot(ref[field], y, marker='o', ms=7, markeredgecolor=INK,
                markerfacecolor='white', markeredgewidth=1.15, zorder=3)
        ax.plot(measured[field], y, marker='o', ms=4.4, markeredgecolor=TEAL,
                markerfacecolor=TEAL, zorder=4)
    ax.set(xlim=(-.30, .46), ylim=(-.5, 2.5), xticks=[-.2, 0, .2, .4],
           yticks=[2, 1, 0], yticklabels=['Expression', 'Other term', 'Total'])
    ax.tick_params(axis='y', length=0, pad=8, labelsize=9.2)
    ax.spines['left'].set_visible(False)
    ax.set_xlabel('Fixed-fit direction margin', fontsize=9.2, labelpad=4)
    _line_key(fig, .632, .292, 'Training reference', INK, 'o', filled=False, fontsize=8.4)
    _line_key(fig, .831, .292, 'Measured', TEAL, 'o', fontsize=8.4)
    for y, field in [(2, 'expression'), (1, 'phenotype'), (0, 'total')]:
        yf = .112 + .184 * ((y+.5)/3)
        for x, value in [(.760, ref[field]), (.957, measured[field])]:
            fig.text(x, yf, f'{value:+.4f}'.replace('-', '−'), fontsize=9.2, ha='right', va='center',
                     color=TEAL if field == 'expression' else INK,
                     weight='bold' if field == 'total' else 'normal')
    fig.text(.062, .025, 'Expression support stays positive; the total direction margin crosses zero.',
             fontsize=8.4, color=MUTED)
    save_figure(fig, out, 3, 'Yeast direction: input refits, scoring rules and fixed-fit background replacement')


def _forest(fig, *, bottom, height, groups, xlim, xticks, xlabel, heading_y):
    """Common direct-labeled interval plot with unsimplified archived endpoints."""
    ax = fig.add_axes([.365, bottom, .385, height])
    n = len(groups)
    clean_axes(ax, 'x')
    ax.axvline(0, color=MUTED, lw=.9, zorder=2)
    for cut in np.arange(n-1) + .5:
        ax.axhline(cut, color=RULE, lw=.6)
    for i, group in enumerate(groups):
        center = n-1-i
        fy = bottom + height * ((center+.5)/n)
        fig.text(.062, fy+.014, group['label'], fontsize=9.2, weight='bold', va='center')
        fig.text(.062, fy-.019, group['reference'], fontsize=8.4, color=MUTED, va='center')
        for offset, (_, _, color, marker), row in zip([.185, -.185], DIRECTION_STYLE, group['rows']):
            estimate, lo, hi = row
            y = center+offset
            ax.errorbar(estimate, y, xerr=[[estimate-lo], [hi-estimate]], fmt=marker,
                        color=color, ms=5, markeredgecolor='white', markeredgewidth=.55,
                        lw=1.25, capsize=2.8, capthick=1.0, zorder=3)
            fig.text(.978, bottom+height*((y+.5)/n),
                     f'{estimate:.2f}  [{lo:.2f}, {hi:.2f}]'.replace('-', '−'),
                     color=color, fontsize=8.8, ha='right', va='center')
    ax.set(xlim=xlim, ylim=(-.5, n-.5), xticks=xticks, yticks=[])
    ax.spines['left'].set_visible(False)
    ax.set_xlabel(xlabel, fontsize=9.2, labelpad=3)
    fig.text(.978, heading_y, 'Estimate [95% range]', ha='right', fontsize=8.4, color=MUTED)
    return ax


def _row(row, columns, multiplier=1):
    return tuple(float(row[column])*multiplier for column in columns)


def figure4(out):
    atr, align, effects, _ = _drug_data()
    numeric_audit()
    fig = new_figure(6.10)
    fig.text(.062, .982, 'Central 95% gene-reweighting ranges', fontsize=8.4, color=MUTED, va='top')
    _line_key(fig, .598, .974, 'Replicate 1 → 2', TEAL, 'o', fontsize=9.2)
    _line_key(fig, .801, .974, 'Replicate 2 → 1', PLUM, 's', fontsize=9.2)

    panel_label(fig, .025, .930, 'a', 'ATR: parents in training · 15,750 held-out pairs')
    groups = []
    for label, reference, candidate, baseline in [
            ('Joint scoring', 'vs nonlinear source addition', 'PaD', 'additive'),
            ('Shared parent effects', 'vs the joint fit alone', 'pad_new', 'PaD')]:
        rows = [_row(_one(atr, input_rep=inp, target_rep=tgt, candidate=candidate, baseline=baseline),
                     ['reduction_percent', 'pct_ci_lo', 'pct_ci_hi'])
                for inp, tgt, _, _ in DIRECTION_STYLE]
        groups.append({'label': label, 'reference': reference, 'rows': rows})
    groups.append({'label': 'Parent correspondence', 'reference': 'vs independent source averaging',
                   'rows': [_row(_one(align, experiment='ATR inhibitor', input_rep=inp, target_rep=tgt),
                                  ['gain_pct', 'low_pct', 'high_pct'])
                            for inp, tgt, _, _ in DIRECTION_STYLE]})
    _forest(fig, bottom=.658, height=.220, groups=groups, xlim=(-1, 18), xticks=[0, 5, 10, 15],
            xlabel='Reduction in total MSE (%)', heading_y=.891)
    separator(fig, .592)

    panel_label(fig, .025, .571, 'b', 'Niraparib: parent correspondence with ATR settings')
    groups = []
    for year, count in [(2022, 6486), (2023, 6258)]:
        rows = [_row(_one(align, experiment=f'PARP inhibitor, {year}', input_rep=inp, target_rep=tgt),
                     ['gain_pct', 'low_pct', 'high_pct'])
                for inp, tgt, _, _ in DIRECTION_STYLE]
        groups.append({'label': f'{year} · {count:,} held-out pairs',
                       'reference': 'vs independent source averaging', 'rows': rows})
    _forest(fig, bottom=.373, height=.147, groups=groups, xlim=(-1.15, 5.1), xticks=[-1, 0, 1, 2, 3, 4, 5],
            xlabel='Reduction in total MSE (%)', heading_y=.532)
    separator(fig, .307)

    panel_label(fig, .025, .292, 'c', 'ATR: parent correspondence on held-out parents')
    fig.text(.062, .244, 'Both parents absent from training · 5,191 test pairs', fontsize=8.4, color=MUTED)
    groups = []
    for contrast, label, reference in [
            ('correspondence_gain_real', 'Measured RNA', 'Synchronous vs independent'),
            ('correspondence_gain_permutation_mean', 'Five RNA replacements', 'Same contrast; five-mapping mean')]:
        rows = [_row(_one(effects, coverage='unseen', input_rep=inp, target_rep=tgt,
                          component='combination', contrast=contrast),
                     ['estimate', 'node_q025', 'node_q975'], 1000)
                for inp, tgt, _, _ in DIRECTION_STYLE]
        groups.append({'label': label, 'reference': reference, 'rows': rows})
    _forest(fig, bottom=.100, height=.140, groups=groups, xlim=(-1.25, 8.8), xticks=[0, 2, 4, 6, 8],
            xlabel='Reduction in residual MSE (×10⁻³)', heading_y=.250)
    real = [_one(effects, coverage='unseen', input_rep=inp, target_rep=tgt,
                 component='combination', contrast='correspondence_gain_real')
            for inp, tgt, _, _ in DIRECTION_STYLE]
    absolute = ' / '.join(f'{r.estimate*1000:.2f}' for r in real)
    relative = ' / '.join(f'{r.relative_reduction_pct:.2f}%' for r in real)
    fig.text(.062, .015,
             f'Measured RNA (1→2 / 2→1): absolute {absolute} ×10⁻³; relative {relative}.',
             fontsize=8.4, color=MUTED)
    save_figure(fig, out, 4, 'Drug response: distinct comparisons and archived gene-reweighting ranges')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    figure3(args.out)
    figure4(args.out)
