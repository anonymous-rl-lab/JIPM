"""Read the locked profile and independently reconstruct both ordered test scores."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
TIE = 1.e-10


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def curve(x, eta, gamma):
    t=np.log(np.where(x>0,x,1.)/.3)
    return (np.asarray(x)>0)*expit(-eta+np.exp(gamma)*np.maximum(t,0.)+np.exp(-gamma)*np.minimum(t,0.))


def sign(x):
    return np.where(x > TIE, 1, np.where(x < -TIE, -1, 0))


def fold_summary(g, name, train_support):
    near = g[g['near_'+name]]
    observed = bool(g.measured.iloc[0])
    annotated = bool(g.annotated.iloc[0])
    support_curve = curve(train_support[:,None], near.eta.to_numpy(), near.gamma.to_numpy())
    lo,hi=near.chi_canonical.agg(['min','max'])
    rec = dict(pair_id=g.pair_id.iloc[0], tolerance=name,annotated=annotated,
               reference_order=g.reference_order.iloc[0],measured=observed,
               x_test=g.x_test.iloc[0],u_test=g.u_test.iloc[0],train_support_percentile=g.train_support_percentile.iloc[0],
               n_train_measured_pairs=len(train_support),n_train_measured_annotated=g.n_train_measured_annotated.iloc[0],
               n_curves=len(near),gamma_min=near.gamma.min(),gamma_max=near.gamma.max(),
               gamma_span_fraction=(near.gamma.max()-near.gamma.min())/(2*np.log(4.)),
               eta_min=near.eta.min(),eta_max=near.eta.max(),retains_constant_family=bool(near.gamma.eq(0).any()),
               chi_canonical_min=lo,chi_canonical_max=hi,
               chi_crosses_zero=bool(lo < -TIE and hi > TIE),
               near_zero=bool((near.chi_canonical.abs()<=TIE).any()),
               chi_reference_min=near.chi_reference.min(),chi_reference_max=near.chi_reference.max(),
               n_fit_reference_positive=int((near.chi_reference>TIE).sum()) if annotated else np.nan,
               n_fit_reference_negative=int((near.chi_reference< -TIE).sum()) if annotated else np.nan,
               rho_test_span=near.rho_test.max()-near.rho_test.min() if observed else np.nan,
               mean_rho_span_train_support=np.mean(np.ptp(support_curve,axis=1)),
               max_rho_span_train_support=np.ptp(support_curve,axis=1).max())
    return rec


def fixed_summary(g, name):
    y = np.r_[g.y_ab,g.y_ba]
    F = np.r_[g.F_ab,g.F_ba]
    chi = np.r_[g.chi_canonical,-g.chi_canonical]
    err = (F-(2*y-1))**2
    v=g.loc[g.annotated,'chi_reference']
    return dict(rule=name,n_pairs=len(g),n_annotated=len(v),correct=int((v>TIE).sum()),
                incorrect=int((v < -TIE).sum()),ties=int((abs(v)<=TIE).sum()),
                wrong_pairs=';'.join(g.loc[g.annotated & (g.chi_reference < -TIE),'reference_order']),
                F_AUROC=roc_auc_score(y,F),F_balanced_MSE=.5*(err[y==1].mean()+err[y==0].mean()),
                chi_AUROC=roc_auc_score(y,chi))


def figure(stab, candidates, out):
    fig, axes=plt.subplots(1,2,figsize=(11.5,4.8),layout='constrained')
    ax,bx=axes
    methods=['strict','broad','absolute_0p001','absolute_0p01']
    labels=['Relative +0.1%','Relative +1%','Absolute +0.001','Absolute +0.01']
    for i,m in enumerate(methods):
        t=stab[stab.tolerance.eq(m)]
        counts=[int(t.loc[t.annotated,'chi_crosses_zero'].sum()),int(t.loc[~t.annotated,'chi_crosses_zero'].sum())]
        ax.barh(i,counts[0],color='#274b67',label='Annotated (21)' if i==0 else None)
        ax.barh(i,counts[1],left=counts[0],color='#78afba',label='Background (63)' if i==0 else None)
        ax.text(sum(counts)+.12,i,f'{counts[0]} + {counts[1]}',va='center',fontsize=10)
    ax.set_yticks(range(4),labels)
    ax.invert_yaxis()
    ax.set_xlabel('Pairs with both signs among accepted curves')
    ax.set_xlim(0,max(5,stab.groupby('tolerance').chi_crosses_zero.sum().max()+2.5))
    ax.set_title('Direction sensitivity in held-out pairs')
    ax.legend(loc='lower right',frameon=False,fontsize=9)
    g=candidates[candidates.pair_id.eq('CWH41|ROT2')].sort_values('gamma')
    bx.axhline(0,color='#787878',lw=.9)
    x=g.gamma.to_numpy()/np.log(4.)
    bx.plot(x,g.chi_reference,color='#81939d',lw=1)
    bx.scatter(x,g.chi_reference,color='#c8d0d4',s=36,label='Profiled')
    for name,color,size in [('broad','#3a9694',40),('strict','#1c4567',43)]:
        b=g['near_'+name].to_numpy()
        bx.scatter(x[b],g.chi_reference.to_numpy()[b],s=size,color=color,label=f'Retained ({name})')
    bx.set(xlabel='Curvature γ / log(4)',ylabel='Margin χ for ROT2 → CWH41',title='Historical single-error case')
    bx.legend(frameon=False,fontsize=9)
    fig.savefig(out/'near_optimal_directions.png',dpi=180)
    fig.savefig(out/'near_optimal_directions.pdf')
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--out',type=Path,default=HERE/'results')
    args=parser.parse_args()
    source=args.source.resolve()
    out=args.out
    pth=out/'inner_profile_locked.csv'
    lock=json.loads((out/'inner_lock.json').read_text())
    assert lock['inner_profile_sha256']==digest(pth)
    assert lock['protocol_sha256']==digest(HERE/'protocol.json')
    assert lock['native_train_source_sha256']==digest(source/'model/fit_curves.py')
    profiles=pd.read_csv(pth,float_precision='round_trip')
    assert len(profiles)==9*84 and profiles.groupby('pair_id').size().eq(9).all()
    module=importlib.util.spec_from_file_location('rho_reference',source/'audit/independent.py')
    ref=importlib.util.module_from_spec(module)
    module.loader.exec_module(ref)
    frame, retained, original, choices, swaps, residual, prox, scale=ref.setup(source)
    by_pair=frame.drop_duplicates('pair').copy()
    by_pair['annotated']=by_pair.pair.isin(frame.loc[frame.label.eq(1),'pair'])
    by_pair['measured']=by_pair.double_observed
    by_pair['x']=np.abs(by_pair.double-by_pair.expected_no_interaction)
    assert (by_pair.measured==by_pair.x.notna()).all()
    assert by_pair.annotated.sum()==21
    choices={c['group']:c for c in choices}
    candidates=[]
    stabs=[]
    identity_errors=[]
    for key,group in profiles.groupby('pair_id',sort=False):
        cfg=choices[key]
        a,b=key.split('|')
        test=frame.index[frame.pair.eq(key)]
        ia, ib = (frame.index[frame.a.eq(x)&frame.b.eq(y)][0] for x,y in [(a,b),(b,a)])
        assert set(test)=={ia,ib} and set(test)==set(cfg['test_indices'])
        train=np.flatnonzero(~(frame.a.isin([a,b])|frame.b.isin([a,b])))
        control=ref.pair_kernel_score(retained,residual,prox,scale,train,np.array([ia,ib]),
            cfg['weights'],cfg['regularization'],0.,0.)
        identity_errors.extend(abs(control-original.iloc[[ia,ib]].score.to_numpy()))
        s=by_pair.loc[by_pair.measured & ~(by_pair.a.isin([a,b])|by_pair.b.isin([a,b]))]
        x_train=s.x.to_numpy()
        x=residual[ia]
        measured=bool(np.isfinite(x))
        y_ab,y_ba=(int(frame.loc[k,'label']) for k in [ia,ib])
        annotated=bool(y_ab or y_ba)
        direction=1 if y_ab else (-1 if y_ba else np.nan)
        ref_order=(a+'→'+b if y_ab else b+'→'+a) if annotated else ''
        rank=(np.sum(x_train<x)+.5*np.sum(x_train==x))/len(s) if measured else np.nan
        rows=[]
        for param in group.to_dict('records'):
            F_ab,F_ba = ref.pair_kernel_score(retained,residual,prox,scale,train,np.array([ia,ib]),
                cfg['weights'],cfg['regularization'],param['eta'],param['gamma'])
            chi=(F_ab-F_ba)/2.
            rows.append(dict(**param,F_ab=F_ab,F_ba=F_ba,chi_canonical=chi,chi_reference=direction*chi,
                F_reference=F_ab if y_ab else (F_ba if y_ba else np.nan),y_ab=y_ab,y_ba=y_ba,
                annotated=annotated,reference_order=ref_order,measured=measured,x_test=x,
                u_test=x/(x+.3) if measured else np.nan,train_support_percentile=rank,
                n_train_measured_annotated=int(s.annotated.sum()),
                rho_test=curve(x,param['eta'],param['gamma']) if measured else np.nan))
        all_curves=pd.DataFrame(rows)
        for name in [k[5:] for k in profiles if k.startswith('near_')]:
            stabs.append(fold_summary(all_curves,name,x_train))
        candidates.extend(rows)
    c=pd.DataFrame(candidates)
    stab=pd.DataFrame(stabs)
    assert max(identity_errors)<5e-8
    for key,g in c.groupby('pair_id'):
        assert (g[g.near_strict].near_broad).all() and (g[g.near_absolute_0p001].near_absolute_0p01).all()
    (out/'outer_reference_check.json').write_text(json.dumps({'compared_ordered_scores':len(identity_errors),
        'max_absolute_error_vs_original_at_eta_gamma_zero':max(identity_errors),
        'source':'v42 archived original score; independent direct NumPy/SciPy kernel construction and solve'},indent=2)+'\n')
    c.to_csv(out/'heldout_profile_756.csv',index=False)
    stab.to_csv(out/'all_pairs_by_tolerance.csv',index=False)
    stab[stab.annotated].to_csv(out/'annotated_pairs_by_tolerance.csv',index=False)
    stab[stab.chi_crosses_zero].to_csv(out/'opposite_calls.csv',index=False)
    c[c.pair_id.eq('CWH41|ROT2')].to_csv(out/'rot2_cwh41.csv',index=False)
    stats=[]
    for (method,ann),g in stab.groupby(['tolerance','annotated']):
        stats.append(dict(tolerance=method,annotated=ann,n_pairs=len(g),mixed_sign=int(g.chi_crosses_zero.sum()),
                     any_tie=int(g.near_zero.sum()),median_n_curves=g.n_curves.median(),
                     min_curves=g.n_curves.min(),max_curves=g.n_curves.max(),median_gamma_span=g.gamma_span_fraction.median(),
                     median_rho_span_observed=g.rho_test_span.median(),
                     median_across_pair_mean_rho_span_on_training=g.mean_rho_span_train_support.median(),
                     min_reference_all_correct=int((g.chi_reference_min>TIE).sum()) if ann else np.nan,
                     max_reference_any_correct=int((g.chi_reference_max>TIE).sum()) if ann else np.nan))
    pd.DataFrame(stats).to_csv(out/'stability_summary.csv',index=False)
    metrics=[fixed_summary(g,f'fixed_gamma_{i}') for i,g in c.groupby('gamma_index')]
    best=c.sort_values(['inner_objective','gamma_index']).drop_duplicates('pair_id')
    metrics.append(fixed_summary(best,'best_within_inner_training'))
    pd.DataFrame(metrics).to_csv(out/'point_predictions_metrics.csv',index=False)
    figure(stab,c,out)
    print(pd.DataFrame(stats).to_string(index=False))


if __name__=='__main__':
    main()
