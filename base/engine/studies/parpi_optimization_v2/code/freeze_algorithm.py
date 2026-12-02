#!/usr/bin/env python3
"""One-time freeze after completed development smoke and numerical replay."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib,json
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT.parent/'pad_external_v1_work'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def main():
    dest=ROOT/'protocol/algorithm_freeze.json'
    if dest.exists():raise SystemExit('A formal freeze already exists; do not replace it.')
    sm=ROOT/'agents/lowrank/stability_summary.json';smoke=json.loads(sm.read_text())
    assert len(smoke['per_seed'])==12 and smoke['all_twelve_seeds_above_five_percent'] and smoke['all_twelve_L_increments_positive']
    for r in smoke['per_seed']:assert r['BLJ_gain_percent_vs_old_K']>=5. and r['optimizer_success']
    # Preserve the same memberships, with the common strict two-column contract.
    manifest=json.loads((ROOT/'protocol/repeated_splits_manifest.json').read_text())
    for year,sub in manifest.items():
        for seed,entry in sub.items():
            p=ROOT/'protocol/repeated_splits'/f'{year}_split_{seed}.csv'
            t=pd.read_csv(p)[['row_id','role']];assert t.row_id.is_unique and set(t.role)=={'train','evaluation'}
            t.to_csv(p,index=False);entry['sha256']=sha(p);entry['path']=str(p)
    dump(ROOT/'protocol/repeated_splits_manifest.json',manifest)
    code=ROOT/'code';files=[code/'run_integrated.py',code/'pad_shared.py',code/'common.py',*sorted((code/'vendor').glob('*.py'))]
    inputs={}
    for year in [2023,2022]:
        data=SOURCE/'parp_data'/str(year)/'data'
        for rep in [1,2]:
            hashes={n:sha(data/n) for n in ['eligible_features.csv','development_targets.csv','gene_expression.npz','gene_quality.csv']}
            hashes['matched_features.npz']=sha(ROOT/f'agents/measurement/matched_features_{year}_D{rep}.npz')
            inputs[f'{year}_D{rep}']=hashes
    cfg={
      'status':'FROZEN_AFTER_TARGET_SMOKE','version':'PaD_shared_v2_20261128',
      'frozen_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
      'user_goal':'At least 5% lower MSE than the previously development-selected K-PMF-b before freezing and expanding experiments.',
      'smoke_gate':{'passed':True,'task_seed_runs':12,'passes_at_5_percent':12,'all_lowrank_increments_positive':True,
                    'summary_sha256':sha(sm),'summary':smoke['summary']},
      'scientific_code_sha256':{str(p.relative_to(code)):sha(p) for p in files},
      'execution_controller_sha256':sha(code/'run_frozen_batch.py'),
      'input_hashes':inputs,
      'landmark_seeds':[20281128,20281129,20281130],
      'prediction_aggregation':'Arithmetic mean of three landmark-seed predictions, not a selected seed.',
      'matched_input':'Exact opposite-repeat guide-matched single measurements; original untreated double measurements. No target repeat input.',
      'model':'Shared gene intercepts + D10 + gene-specific untreated interaction slope + gene-specific partner-drug slope + signed rank-2 interaction + ordinary joint kernel J.',
      'kernel':{'family':'J','m':1536,'pca':64,'we':0.1,'wd':1.0,'ridge_alpha':0.1},
      'background':{'gene_penalty_by_job':{'2023_D1':3.,'2023_D2':3.,'2022_D1':3.,'2022_D2':1.},
                    'intercept_penalty':0.,'D10_penalty_ratio':0.0001,'context_penalty_ratio':10.},
      'lowrank':{'rank':2,'factor_penalty':1.,'penalty_units':'Training-target standardized units',
                 'loss_mode':'directed','initialization':'spectral','initializer_seed':20261128,
                 'actual_manifold':'V_k=+/-U_k from signed spectral initialization; signed rank 2, not an antisymmetric gain.',
                 'optimizer':'L-BFGS-B','maxiter':800,'ftol':1e-12,'gtol':1e-6,
                 'acceptance':'success, finite objective/predictions, grad_inf<1e-3, background_stationarity_inf<1e-5',
                 'stopping_note':'Observed success is function-tolerance convergence; not a claim that every gradient reaches gtol.'},
      'preprocessing':'All target normalization, D means/scales, PCA, distance medians, landmarks and fitted gene coefficients use current training rows only.',
      'cold_prediction':'Unknown gene-ID coefficients and free latent pair corrections are zero; D10 and continuous kernel remain active. Cold results are secondary.',
      'repeated_split_seeds':[271828,314159,161803,141421,173205],
      'approved_split_sha256':{y:{s:e['sha256'] for s,e in sub.items()} for y,sub in manifest.items()},
      'resplit_protocol':'Five fixed warm-pair splits of original train/development pool. Same row_id/role bytes for both directions and every model; no hyperparameter reselection.',
      'external_baselines':{'runner_sha256':sha(ROOT/'agents/lowrank/run_fixed_external_split.py'),
                            'specification_sha256':sha(ROOT/'agents/lowrank/fixed_external_runner_spec.json'),
                            'models':['MF-b','K-PMF-b'],'fixed_config':'Original selected raw endpoint rank8, factor/bias lambda1, RNA row kernel for K-PMF-b; original numerically converged runner; refit on each identical repeat split.'},
      'full_protocol':{'fit':'Original train+development','evaluate':'All original warm, strict-gene, bridge holdouts',
                       'batches':[2023,2022],'directions':['D1_Y2','D2_Y1'],
                       'primary_group':'primary_pair_test','secondary_groups':['strict_gene_test','bridge_secondary_only'],
                       'models':['PaD_shared','matched_no_L','no_gene_context','no_joint_residual','matched_D','matched_additive','matched_PaD_mix'],
                       'ablations':'Same frozen numerical configuration; mechanistic ablations, not individually tuned algorithms.',
                       'prediction_seal':'All full jobs must complete and all prediction hashes must be sealed before new holdout scoring.',
                       'comparison':'Original selected K-PMF-b, MF-b, ordinary J, old PaD; all on exactly matched identities.',
                       'uncertainty':'2000 paired gene-node bootstrap draws, conditional on fixed fitted predictors; average directions per pair before averaging losses.',
                       'scope':'Historical holdout after this freeze; not a new independent biological or cross-laboratory replication.'},
      'negative_probes_preserved':['Oversized free low rank','Explicit PC polynomial blocks','RNA-smoothed gene coefficient prior','Larger landmark budget without gain','Guide-position and context-ratio refinements without enough gain'],
      'validation_artifacts':{str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'validation/integrated_2023_D1/completion.json',ROOT/'validation/integrated_2022_D2/completion.json']},
      'source_experiment_mutated':False,
    }
    payload=json.dumps(cfg,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    with dest.open('x') as f:f.write(payload)
    (ROOT/'protocol/algorithm_freeze.sha256').write_text(sha(dest)+'  algorithm_freeze.json\n')
    print(json.dumps({'freeze':str(dest),'sha256':sha(dest),'smoke_passes':12}))

if __name__=='__main__':main()
