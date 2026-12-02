"""Audited redraws of Figures 5–6, using released counts and sealed ledgers.

No fitting, selection, or outcome definition is changed.  Run this file with
--out to create the two PDF/SVG/PNG triplets and --audit for the audit record.
"""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, FancyBboxPatch

from figure_style import (
    INK, MUTED, TEAL, PLUM, RUST, GOLD, RULE, GRID, PALE, PALE_TEAL,
    new_figure, panel_label, separator, save_figure,
)

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent
DATA = SOURCE / 'Figures4-6' / 'data'
PARPI = SOURCE / 'PARPi_v48'
AUDIT = SOURCE / 'Audit'


def _line(fig, x0, x1, y, color=RULE, lw=.7):
    fig.add_artist(Line2D([x0, x1], [y, y], transform=fig.transFigure,
                          color=color, lw=lw))

def _text(fig, x, y, text, size=9.2, color=INK, weight='normal',
          ha='left', va='center', **kwargs):
    return fig.text(x, y, text, fontsize=size, color=color, weight=weight,
                    ha=ha, va=va, **kwargs)

def _fraction_bars(fig, x, y, w, h, counts, denominator):
    """Four model rows, one common 0–100% scale; labels retain exact counts."""
    ax = fig.add_axes([x, y, w, h])
    ys = np.arange(3, -1, -1)
    colors = [PLUM, PLUM, PLUM, TEAL]
    alphas = [.45, .67, .9, 1.]
    for yy, n, color, alpha in zip(ys, counts, colors, alphas):
        value = n / denominator * 100
        ax.barh(yy, value, height=.43, color=color, alpha=alpha, zorder=3)
        ax.text(value+3.1, yy, f'{n:,}', ha='left', va='center',
                fontsize=9.2, color=TEAL if yy == 0 else INK,
                weight='bold' if yy == 0 else 'normal')
    ax.set(xlim=(0, 117), ylim=(-.5, 3.5), yticks=[], xticks=[0, 50, 100])
    ax.set_xticklabels(['0', '50', '100%'], fontsize=8.4)
    ax.grid(axis='x', color=GRID, lw=.55, zorder=0)
    ax.tick_params(axis='x', length=2, pad=2)
    for s in ax.spines.values():
        s.set_visible(False)
    return ax


def figure5(out):
    stats = pd.read_csv(DATA/'fong_scorecard.csv').set_index('reference')
    strata = pd.read_csv(DATA/'fong_switches.csv').query("stratum == 'switch'").set_index('factor')
    changes = pd.read_csv(DATA/'fong_changes.csv').set_index(['reference', 'factor'])
    refs = ['tm_legacy_simple', 'tm_legacy_add', 'end_all_best']
    names = ['Simple rule', 'Source additive', 'Separate endpoints', 'JIPM']
    inputs = ['1 early culture', '1 early culture', '2 early cultures + parent RNA',
              '2 early cultures + parent IDs']
    candidate = stats.loc[refs[0]]
    fig = new_figure(6.15)

    panel_label(fig, .035, .984, 'a', 'Early measurements predict paired day-9 assignments')
    fig.add_artist(FancyBboxPatch((.048, .847), .91, .100,
        boxstyle='round,pad=.004,rounding_size=.009', transform=fig.transFigure,
        facecolor=PALE, edgecolor='none', zorder=0))
    _text(fig, .061, .926, 'Two cell lines × two cultures', weight='bold')
    _text(fig, .061, .892, 'Both cell lines correct in one culture = 1 decision', size=8.5)
    _text(fig, .061, .860, 'Strict pair: all four assignments correct', color=TEAL, weight='bold')
    for x, name in [(.642, 'MCF7'), (.852, 'MDA-MB-231')]:
        _text(fig, x, .930, name, size=9., ha='center')
    for y, row in [(.896, 'Culture 1'), (.862, 'Culture 2')]:
        _text(fig, .558, y, row, size=8.4, ha='right', color=MUTED)
        for x in [.642, .852]:
            fig.add_artist(Rectangle((x-.069, y-.014), .138, .028,
                transform=fig.transFigure, facecolor=PALE_TEAL, edgecolor=TEAL, lw=.6))
            _text(fig, x, y, '✓', size=10., ha='center', color=TEAL, weight='bold')

    columns = [( .335, 'Both cell lines', '/5,426 culture decisions', 'overall', 5426),
               ( .556, 'Strict switches', '/326 pairs', 'switch', 326),
               ( .777, 'Strict stable', '/813 pairs', 'stable', 813)]
    y, h = .610, .173
    for x, title, denom, field, n in columns:
        _text(fig, x+.085, .824, title, size=9.2, weight='bold', ha='center')
        _text(fig, x+.085, .802, denom, size=8.4, color=MUTED, ha='center')
        values = [int(stats.at[r, field+'_reference_correct']) for r in refs]
        values += [int(candidate[field+'_candidate_correct'])]
        _fraction_bars(fig, x, y, .180, h, values, n)
    for i, (name, inp) in enumerate(zip(names, inputs)):
        yy = y+(3.5-i)/4*h
        _text(fig, .052, yy+.010, name, size=9.2,
              weight='bold' if name == 'JIPM' else 'normal',
              color=TEAL if name == 'JIPM' else INK)
        _text(fig, .052, yy-.012, inp, size=8.4, color=MUTED)
    separator(fig, .546)
    panel_label(fig, .035, .527, 'b', 'Paired gains and losses in strict switches')
    ax = fig.add_axes([.341, .395, .430, .087])
    ax.axvline(0, color=INK, lw=.7)
    for i, ref in enumerate(refs):
        row = stats.loc[ref]
        yy = 2-i
        gain, loss = int(row.switch_repaired), int(row.switch_broken)
        ax.barh(yy, -loss, height=.42, color=RUST)
        ax.barh(yy, gain, height=.42, color=TEAL)
        ax.text(-loss-1.8, yy, str(loss), ha='right', va='center', fontsize=9.2, color=RUST)
        ax.text(gain+1.8, yy, str(gain), ha='left', va='center', fontsize=9.2, color=TEAL)
        _text(fig, .875, .395+(yy+.5)/3*.087, f'{gain-loss:+d}',
              ha='center', weight='bold', color=TEAL if gain>loss else INK)
    ax.set(xlim=(-26, 58), ylim=(-.5, 2.5), xticks=[], yticks=[2,1,0],
           yticklabels=names[:3])
    ax.tick_params(axis='y', length=0, pad=7, labelsize=9.2)
    for s in ax.spines.values():
        s.set_visible(False)
    _text(fig, .875, .495, 'Net pairs', size=8.4, color=MUTED, ha='center')
    _text(fig, .555, .366, 'Lost  ←     JIPM versus each comparator     →  Gained',
          size=8.6, color=MUTED, ha='center')

    separator(fig, .342)
    panel_label(fig, .035, .323, 'c', 'Retrospective readout strata of confirmed switches')
    _text(fig, .052, .281, 'Day-9 parent and double measurements define these evaluation strata.',
          size=8.6, color=MUTED)
    factors = [('parent_order', 'Parent order', '80 pairs'),
               ('midpoint_side', 'Double midpoint side', '155 pairs'),
               ('factor_differs_by_repeat', 'Different factors', '91 pairs')]
    y, h = .066, .145
    for x, (key, title, denom) in zip([.335, .556, .777], factors):
        _text(fig, x+.085, .250, title, size=9., weight='bold', ha='center')
        _text(fig, x+.085, .228, denom, size=8.4, color=MUTED, ha='center')
        n, hit = int(strata.at[key, 'n']), int(strata.at[key, 'JIPM_strict_hit'])
        values = [hit-int(changes.at[(r,key),'net']) for r in refs]+[hit]
        _fraction_bars(fig, x, y, .180, h, values, n)
    for i, name in enumerate(names):
        _text(fig, .052, y+(3.5-i)/4*h, name,
              color=TEAL if name == 'JIPM' else INK,
              weight='bold' if name == 'JIPM' else 'normal')
    _text(fig, .052, .018, 'Bar lengths show recovered fractions; labels retain exact counts.',
          size=8.5, color=MUTED)
    save_figure(fig, out, 5, 'Paired parent assignments: scoring, information access, and evaluation strata')


def _rate_dots(fig, rect, values, colors, markers, xlim, ticks):
    ax = fig.add_axes(rect)
    for yy, value, color, marker in zip([2,1,0], values, colors, markers):
        ax.scatter(value, yy, s=29, marker=marker, color=color, zorder=3)
        ax.annotate(f'{value:.2f}', (value, yy), xytext=(5, 0),
                    textcoords='offset points', ha='left', va='center',
                    fontsize=9., color=color)
    ax.set(xlim=xlim, ylim=(-.40, 2.75), yticks=[], xticks=ticks)
    ax.tick_params(axis='x', labelsize=8.4, pad=2)
    ax.grid(axis='x', color=GRID, lw=.5)
    ax.spines['left'].set_visible(False)
    return ax


def _year_dots(fig, rect, values):
    ax = fig.add_axes(rect)
    for yy, value, color, marker, fill in zip([2,1,0], values,
            [PLUM,TEAL,TEAL], ['s','o','D'], [PLUM,TEAL,'white']):
        ax.scatter(value, yy, s=29, marker=marker, edgecolors=color,
                   facecolors=fill, linewidths=1.1, zorder=3)
        ax.annotate(str(value), (value, yy), xytext=(5, 0),
                    textcoords='offset points', ha='left', va='center',
                    fontsize=9.2, color=color)
    ax.set(xlim=(422,487), ylim=(-.40,2.75), xticks=[430,470], yticks=[])
    ax.tick_params(axis='x', labelsize=8.4, pad=2)
    ax.grid(axis='x', color=GRID, lw=.5)
    ax.spines['left'].set_visible(False)
    return ax


def figure6(out):
    rates = pd.read_csv(DATA/'nomination_rates.csv').set_index(['scope','reference'])
    counts = pd.read_csv(PARPI/'fig6_counts.csv').set_index('method')
    ceilings = pd.read_csv(PARPI/'fig6_ceiling.csv').set_index('source_year')
    opportunities = pd.read_csv(AUDIT/'PARPi_v48/within_disagreement_opportunities.csv').set_index(['method','reference_choices'])
    fig = new_figure(6.2)

    panel_label(fig, .035, .984, 'a', 'Native JIPM: common pools', fontsize=10.)
    _text(fig, .054, .941, 'Rates (%) · opposite repeat · equal task weights', size=8.4, color=MUTED)
    _text(fig, .279, .905, 'Strong hit', size=9., weight='bold', ha='center')
    _text(fig, .425, .905, 'First place', size=9., weight='bold', ha='center')
    row = rates.loc['within_common','partner_single']
    kpmf = rates.loc['within_common','kpmf']
    strong = 100*np.array([row.unified_hits_rate,kpmf.reference_hits_rate,row.reference_hits_rate])
    first = 100*np.array([row.unified_best_rate,kpmf.reference_best_rate,row.reference_best_rate])
    colors, markers = [TEAL,PLUM,MUTED], ['o','s','^']
    rect = [.227,.766,.107,.115]
    _rate_dots(fig, rect, strong, colors, markers, (91.5,97), [92,96])
    _rate_dots(fig, [.373,.766,.107,.115], first, colors, markers, (71.5,78.5), [72,77])
    for yy, name, color in zip([2,1,0], ['JIPM','K-PMF-b','Partner single'], colors):
        _text(fig,.054,.766+(yy+.40)/3.15*.115,name,color=color,
              weight='bold' if name=='JIPM' else 'normal')
    _line(fig,.054,.481,.720)
    _text(fig,.054,.692,'Full pools · 1,174 decisions',weight='bold')
    _text(fig,.054,.660,'JIPM 1,113  vs  K-PMF-b 1,095',size=9.2)
    _text(fig,.054,.626,'22 strong hits gained',color=TEAL,weight='bold')
    _text(fig,.310,.626,'4 lost',color=RUST,weight='bold')
    _text(fig,.054,.577,'Common pools vs partner single: +0.77 pp',size=8.8)
    _text(fig,.054,.548,'95% anchor-reweighting range: −0.27 to +1.84',size=8.4,color=MUTED)

    panel_label(fig,.525,.984,'b','Untreated correction: within year',fontsize=10.)
    _text(fig,.545,.941,'First place in the opposite repeat',size=8.6,color=MUTED)
    for x,year,n in [(.788,2022,592),(.914,2023,582)]:
        _text(fig,x,.913,str(year),size=9.2,weight='bold',ha='center')
        _text(fig,x,.891,f'/{n}',size=8.4,color=MUTED,ha='center')
    keys = ['original_pair','functional_disagree','functional']
    _year_dots(fig,[.741,.764,.095,.105],[int(counts.at[k,'within_2022']) for k in keys])
    _year_dots(fig,[.867,.764,.095,.105],[int(counts.at[k,'within_2023']) for k in keys])
    labels = ['Rank-four reference','Restricted correction','Full (diagnostic)']
    for yy,name in zip([2,1,0],labels):
        _text(fig,.545,.764+(yy+.40)/3.15*.105,name,size=9.,
              color=PLUM if yy==2 else TEAL)
    _text(fig,.545,.718,'Totals: 908 → 915 → 934 /1,174',size=9.2)
    _text(fig,.545,.686,'Paired changes versus rank-four reference',size=8.4,color=MUTED)
    ax=fig.add_axes([.744,.610,.175,.064])
    for yy,key in [(1,'functional_disagree'),(0,'functional')]:
        gain,loss = int(counts.at[key,'gained']),int(counts.at[key,'lost'])
        ax.barh(yy,-loss,height=.37,color=RUST)
        ax.barh(yy,gain,height=.37,color=TEAL)
        ax.text(-loss-2.2,yy,str(loss),ha='right',va='center',fontsize=9.,color=RUST)
        ax.text(gain+2.2,yy,str(gain),ha='left',va='center',fontsize=9.,color=TEAL)
        _text(fig,.963,.610+(yy+.5)/2*.064,f'+{gain-loss}',size=9.,ha='right',weight='bold')
    ax.axvline(0,color=INK,lw=.6)
    ax.set(xlim=(-35,65),ylim=(-.5,1.5),xticks=[],yticks=[])
    for s in ax.spines.values():s.set_visible(False)
    _text(fig,.545,.658,'Restricted',size=9.)
    _text(fig,.545,.626,'Full (diagnostic)',size=9.)
    _text(fig,.963,.689,'Net',size=8.4,color=MUTED,ha='right')
    _text(fig,.545,.577,'2023: all three recover 473/582',size=9.2,weight='bold')

    separator(fig,.516)
    panel_label(fig,.035,.496,'c','Opening agreed nominations',fontsize=10.)
    _text(fig,.054,.453,'Retrospective subgroup: 133 slots',size=9.2,weight='bold')
    _text(fig,.054,.417,'Both references chose the same wrong partner;',size=9.)
    _text(fig,.054,.391,'the measured winner was on the shortlist.',size=9.)
    n = int(opportunities.at[('functional','E_equals_B'),'opportunities_153'])
    repaired = int(opportunities.at[('functional','E_equals_B'),'repairs_153'])
    _text(fig,.054,.355,f'Restricted: 0/{n}  →  Full diagnostic: {repaired}/{n}',size=9.,color=TEAL)
    ax=fig.add_axes([.054,.296,.427,.040])
    ax.barh(0,repaired,height=.85,color=TEAL)
    ax.barh(0,n-repaired,left=repaired,height=.85,color=RULE)
    ax.text(repaired/2,0,str(repaired),ha='center',va='center',color='white',weight='bold',fontsize=10)
    ax.text(repaired+(n-repaired)/2,0,str(n-repaired),ha='center',va='center',color=INK,fontsize=9.2)
    ax.set(xlim=(0,n),ylim=(-.5,.5));ax.axis('off')
    _text(fig,.054,.278,'Recovered',size=8.5,color=TEAL)
    _text(fig,.481,.278,'Still incorrect',size=8.5,color=MUTED,ha='right')
    _line(fig,.054,.481,.252)
    _text(fig,.054,.227,'All 1,174 slots: full versus restricted',size=9.2,weight='bold')
    ax=fig.add_axes([.139,.153,.270,.042])
    ax.barh(0,-12,height=.62,color=RUST)
    ax.barh(0,31,height=.62,color=TEAL)
    ax.axvline(0,color=INK,lw=.6)
    ax.text(-13.7,0,'12 lost',ha='right',va='center',fontsize=9.2,color=RUST)
    ax.text(32.7,0,'31 gained',ha='left',va='center',fontsize=9.2,color=TEAL)
    ax.set(xlim=(-16,35),ylim=(-.5,.5));ax.axis('off')
    _text(fig,.054,.116,'915 → 934 first places: net +19',size=10.,weight='bold')

    panel_label(fig,.525,.496,'d','Cross-year: both repeats must hit',fontsize=10.)
    _text(fig,.545,.453,'Negative + top decile · 291 anchors/direction',size=8.4,color=MUTED)
    for x,label in [(.790,'2022→2023'),(.921,'2023→2022')]:
        _text(fig,x,.416,label,size=9.,weight='bold',ha='center')
    keys=['partner_single','equal_rank','original_pair','functional_disagree','functional']
    labels=['Partner single','Equal rank','Rank-four reference','Restricted','Full (diagnostic)']
    row_y = [.380,.347,.314,.281,.248]
    for i,(key,label,yy) in enumerate(zip(keys,labels,row_y)):
        color=TEAL if key.startswith('functional') else PLUM if key in ['equal_rank','original_pair'] else MUTED
        _text(fig,.545,yy,label,size=9.,color=color,
              weight='bold' if key in ['equal_rank','functional_disagree'] else 'normal')
        for x,col in [(.742,'cross_from_2022'),(.873,'cross_from_2023')]:
            value=int(counts.at[key,col])
            # Small aligned dot tracks expose ordering; exact counts stay in a clean column.
            xa=x+.071*(value-258)/28
            _line(fig,x,x+.071,yy,color=GRID,lw=1.)
            fig.add_artist(Line2D([xa],[yy],transform=fig.transFigure,
                marker='D' if key=='functional' else 'o', markersize=4.3,
                markerfacecolor='white' if key=='functional' else color,
                markeredgecolor=color,linestyle='none'))
            _text(fig,x+.098,yy,str(value),ha='right',size=9.2,color=color,
                  weight='bold' if key in ['equal_rank','functional_disagree'] else 'normal')
    for x in [.742,.873]:
        _line(fig,x,x+.071,.222,color=MUTED,lw=.65)
        for value in [260,280]:
            xx=x+.071*(value-258)/28
            fig.add_artist(Line2D([xx,xx],[.222,.217],transform=fig.transFigure,
                                  color=MUTED,lw=.65))
            _text(fig,xx,.204,str(value),size=8.4,color=MUTED,ha='center')
    _text(fig,.545,.204,'Hits (common scale)',size=8.4,color=MUTED)
    _line(fig,.545,.973,.183)
    _text(fig,.545,.160,'Restricted ceiling',size=8.6,color=MUTED)
    for x,year in [(.840,2022),(.971,2023)]:
        _text(fig,x,.160,str(int(ceilings.at[year,'perfect_selection_hits'])),
              size=9.2,color=GOLD,ha='right',weight='bold')
    _text(fig,.545,.133,'Retrospective, among permitted nominees.',size=8.4,color=MUTED)
    _text(fig,.545,.104,'Same nominees, pools and two-repeat criterion:',size=8.4,color=MUTED)
    _text(fig,.545,.070,'4 source gains → 3 target ties + 1 loss',size=9.2,weight='bold')
    save_figure(fig,out,6,'Niraparib decisions: pool scope, correction permissions, and year transfer')


def scientific_audit(path):
    """Reconcile plotted summaries with released individual-pair/slot records."""
    checks=[]
    def check(name, actual, expected):
        if isinstance(actual,np.generic):actual=actual.item()
        ok=actual==expected
        checks.append({'check':name,'actual':actual,'expected':expected,'pass':bool(ok)})
        if not ok:raise AssertionError((name,actual,expected))
    fong=pd.read_csv(AUDIT/'Fong_pair_ledger.csv.gz')
    check('Fong held-out pairs',len(fong),2713)
    for stratum,n,hits in [('switch',326,164),('stable',813,638)]:
        s=fong[fong.stratum.eq(stratum)]
        check(f'Fong {stratum} pairs',len(s),n)
        check(f'Fong {stratum} JIPM hits',int(s.JIPM_strict_hit.sum()),hits)
    strata=pd.read_csv(DATA/'fong_switches.csv').query("stratum == 'switch'")
    for r in strata.itertuples():
        s=fong[fong.stratum.eq('switch')&fong.factor.eq(r.factor)]
        check('Fong stratum denominator: '+r.factor,len(s),int(r.n))
        check('Fong stratum hits: '+r.factor,int(s.JIPM_strict_hit.sum()),int(r.JIPM_strict_hit))
    fstats=pd.read_csv(DATA/'fong_scorecard.csv').set_index('reference')
    changes=pd.read_csv(DATA/'fong_changes.csv')
    for ref,r in fstats.iterrows():
        check(ref+' overall denominator',int(r.overall_n),2*len(fong))
        for field in ['overall','switch','stable']:
            check(ref+' '+field+' paired count identity',
                  int(r[field+'_candidate_correct']-r[field+'_reference_correct']),
                  int(r[field+'_repaired']-r[field+'_broken']))
        s=changes[changes.reference.eq(ref)]
        check(ref+' stratum gains reconcile',int(s.repaired.sum()),int(r.switch_repaired))
        check(ref+' stratum losses reconcile',int(s.broken.sum()),int(r.switch_broken))
    slots=pd.read_csv(AUDIT/'PARPi_v48/all_scored_slots.csv.gz')
    counts=pd.read_csv(PARPI/'fig6_counts.csv').set_index('method')
    functional=slots[slots.method.eq('functional')]
    model_columns={'partner_single':'single','equal_rank':'equal','original_pair':'base'}
    for key in counts.index:
        if key in model_columns:
            d=functional;prefix=model_columns[key]
        else:
            d=slots[slots.method.eq(key)];prefix='selected'
        within=d[d.scope.eq('within')]
        check(key+' within denominator',len(within),1174)
        for year in [2022,2023]:
            q=within[within.source_year.eq(year)]
            check(key+f' first places {year}',int(q[prefix+'_exact'].sum()),int(counts.at[key,f'within_{year}']))
            q=d[d.scope.eq('cross')&d.source_year.eq(year)]
            check(key+f' transfer denominator {year}',len(q),291)
            check(key+f' both-repeat hits {year}',int((q[prefix+'_hit1']&q[prefix+'_hit2']).sum()),int(counts.at[key,f'cross_from_{year}']))
        if key in ['functional','functional_disagree']:
            check(key+' first-place gains',int((within.selected_exact&~within.base_exact).sum()),int(counts.at[key,'gained']))
            check(key+' first-place losses',int((~within.selected_exact&within.base_exact).sum()),int(counts.at[key,'lost']))
    d=functional[functional.scope.eq('within')]
    subgroup=d[d.equal_partner_id.eq(d.base_partner_id)&~d.base_exact&d.shortlist_exact]
    check('Retrospective agreed-wrong subgroup',len(subgroup),133)
    check('Full correction recovers agreed-wrong subgroup',int(subgroup.selected_exact.sum()),31)
    restricted=slots[slots.method.eq('functional_disagree')&slots.scope.eq('within')]
    key=['source_year','input_rep','anchor_id']
    paired=d.merge(restricted,on=key,suffixes=('_full','_restricted'),validate='one_to_one')
    check('Full vs restricted comparison denominator',len(paired),1174)
    check('Full vs restricted additional gains',int((paired.selected_exact_full&~paired.selected_exact_restricted).sum()),31)
    check('Full vs restricted additional losses',int((~paired.selected_exact_full&paired.selected_exact_restricted).sum()),12)
    for yr in [2022,2023]:
        for rep in [1,2]:
            s=d[d.source_year.eq(yr)&d.input_rep.eq(rep)]
            r=restricted[restricted.source_year.eq(yr)&restricted.input_rep.eq(rep)]
            if yr==2023:
                check(f'2023 repeat {rep}: full ties rank-four',int(s.selected_exact.sum()-s.base_exact.sum()),0)
                check(f'2023 repeat {rep}: restricted ties rank-four',int(r.selected_exact.sum()-r.base_exact.sum()),0)
    transitions=pd.read_csv(PARPI/'transfer/fixed_changed_choices.csv')
    q=transitions[transitions.comparator.eq('equal')]
    source=q[q.evaluation_role.eq('source')]
    target=q[q.evaluation_role.eq('target')]
    joined=source.merge(target,on=['source_year','target_year','anchor_id'],suffixes=('_source','_target'),validate='one_to_one')
    gains=joined[joined.change_hit_both_source.eq(1)]
    check('Fixed nominees: source-year gains vs equal rank',len(gains),4)
    check('Fixed nominees: gains become target ties',int(gains.change_hit_both_target.eq(0).sum()),3)
    check('Fixed nominees: gains become target loss',int(gains.change_hit_both_target.eq(-1).sum()),1)
    sources=[DATA/'fong_scorecard.csv',DATA/'fong_switches.csv',DATA/'fong_changes.csv',
        DATA/'nomination_rates.csv',PARPI/'fig6_counts.csv',PARPI/'fig6_ceiling.csv',
        AUDIT/'Fong_pair_ledger.csv.gz',AUDIT/'PARPi_v48/all_scored_slots.csv.gz',
        AUDIT/'PARPi_v48/within_disagreement_opportunities.csv',
        PARPI/'transfer/fixed_changed_choices.csv',PARPI/'transfer/fixed_nomination_counts.csv',
        PARPI/'transfer/fixed_nomination_transitions.csv']
    report={
        'status':'PASS_NUMERIC_AUDIT','figures':[5,6],
        'numeric_checks':checks,
        'sources':[{'file':str(p.relative_to(SOURCE)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sources],
        'findings':[
            'Original Figure 5 relied on caption prose for the four-assignment strict criterion; the figure now draws the two-culture by two-cell-line scoring matrix.',
            'The 5,426 culture decisions, 326 strict-switch pairs, and 813 strict-stable pairs are different denominators and remain separate.',
            'Original reference inputs and the enriched two-culture endpoint control differ; direct input labels now expose those differences.',
            'The separate-endpoint control ties JIPM on strict switch and stable counts, including the midpoint stratum; these ties remain visible.',
            'Figure 5c is retrospective evaluation stratification using the held-out day-9 double, not model development.',
            'Figure 6a separates common-pool rates from full-pool paired counts; the partner-single first-place advantage remains visible.',
            'Figure 6b preserves separate 2022 and 2023 counts and explicit ties in each 2023 replicate view.',
            'The 31/133 conditional recovery is separated from the 31 gained minus 12 lost across all 1,174 slots.',
            'Cross-year scoring compares fixed nominees under a two-repeat strong-hit criterion, with equal ranking retained as the direct comparator.',
        ],
        'unchanged':['Source data','Fitted predictions','Nominees','Success criteria','All denominators','Negative and tied results'],
        'caption_files':['Manuscript/sections/figure_5.tex','Manuscript/sections/figure_6.tex'],
        'visual_review':{'status':'PENDING_RENDER_REVIEW','width_inches':7.2,'heights_inches':{'Fig5':6.15,'Fig6':6.2},'main_font_pt':9.2,'minimum_annotation_pt':8.4},
    }
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--audit',type=Path)
    args=p.parse_args()
    figure5(args.out)
    figure6(args.out)
    if args.audit:
        report=scientific_audit(args.audit)
        print(f'Numeric audit: {len(report["numeric_checks"])} checks passed.')
