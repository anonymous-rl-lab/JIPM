"""Calibrate only WT marginals and metadata, then seal the simulation protocol.

No model prediction and no deletion-to-other-gene expression effect is used.
Existing real-reference files are read-only. Zero-WT genes are unobservable;
their latent simulation parameters will be borrowed independently and masked.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parents[1]/'pad_new_relation_v1'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    if (ROOT/'simulation_protocol_seal.json').exists():
        raise RuntimeError('Do not overwrite a frozen simulation protocol.')
    with np.load(OLD/'reference_control_results/nominated_Control_readouts.npz',allow_pickle=False) as z:
        names=z['readouts'].copy()
        groups=z['genotype_systematic'].copy()
        lib=z['library_umi'].copy()
        wt=groups=='__WT__'
        raw=z['raw_umi'][wt].copy()
    assert raw.min()>=0
    x=raw/lib[wt,None]
    q=x.mean(axis=0)
    v=x.var(axis=0,ddof=1)
    h=float(np.mean(1/lib[wt]))
    latent=np.maximum(0,(v-q*(1-q)*h)/(1-h))
    phi=np.divide(latent,q*q,out=np.zeros_like(q),where=q>0)
    assert np.all(q*phi<1-q)
    indices={g:i for i,g in enumerate(names)}
    n=pd.read_csv(OLD/'nomination/nominees_frozen.csv',usecols=['pair_id','target_a','target_b','systematic_a','systematic_b','n_cells_a','n_cells_b'])
    n['a_index']=n.systematic_a.map(indices)
    n['b_index']=n.systematic_b.map(indices)
    n.to_csv(ROOT/'pair_identity_and_cell_counts.csv',index=False)
    group_n=np.asarray([int(np.sum(groups==g)) for g in names])
    assert all(group_n[r.a_index]==r.n_cells_a and group_n[r.b_index]==r.n_cells_b for r in n.itertuples())
    np.savez_compressed(ROOT/'calibration_WT_and_coverage.npz',readouts=names,q=q,
        latent_relative_variance=phi,WT_library_pool=lib[wt],all_library_pool=lib,
        observed_WT_detected=(raw>0).sum(0),observed_WT_n=wt.sum(),
        observed_group_n=group_n,observed_WT_cp10k_variance=v*1e8,
        unobservable_WT=q==0)
    pd.DataFrame(dict(readout=names,WT_mean_cp10k=q*1e4,WT_variance_cp10k=v*1e8,
        estimated_latent_CV_squared=phi,WT_detected=(raw>0).sum(0),
        zero_WT_unobservable=q==0,focal_cell_count=group_n)).to_csv(ROOT/'WT_marginal_calibration.csv',index=False)
    scenarios=[
        dict(id='ideal_dense',depth_multiplier=1,cell_multiplier=1,ideal=True,null_only=False,extra_missing_fraction=0.),
        dict(id='current_sparse',depth_multiplier=1,cell_multiplier=1,ideal=False,null_only=False,extra_missing_fraction=0.),
        dict(id='depth_x10',depth_multiplier=10,cell_multiplier=1,ideal=False,null_only=False,extra_missing_fraction=0.),
        dict(id='cells_x10',depth_multiplier=1,cell_multiplier=10,ideal=False,null_only=False,extra_missing_fraction=0.),
        dict(id='depth_x10_cells_x10',depth_multiplier=10,cell_multiplier=10,ideal=False,null_only=False,extra_missing_fraction=0.),
        dict(id='depth_x10_cells_x10_missing10pct',depth_multiplier=10,cell_multiplier=10,ideal=False,null_only=False,extra_missing_fraction=.1),
        dict(id='current_sparse_all_null',depth_multiplier=1,cell_multiplier=1,ideal=False,null_only=True,extra_missing_fraction=0.),
    ]
    protocol=dict(version='PaD_reference_simulation_v1',created_utc=datetime.now(timezone.utc).isoformat(),
        scope='Measurement/reference performance only; does not test PaD/AJ prediction accuracy.',
        n_pairs=386,n_readouts=67,n_claims_per_family=1544,seeds=list(range(731001,731011)),scenarios=scenarios,
        fixed_reference=dict(delta_log2=.5,alpha=.05,source_script=str(OLD/'gse274661/reference_control.py'),
            source_script_sha256=sha(OLD/'gse274661/reference_control.py'),
            source_protocol_sha256=sha(OLD/'gse274661/reference_protocol.json'),
            rules=json.loads((OLD/'gse274661/reference_protocol.json').read_text())['applicability_qc']),
        truth=dict(classes={'A_to_B':97,'B_to_A':97,'bidirectional_effect':96,'both_within_margin':96},
            assignment='Uniform seeded permutation, independent of gene identity, all model scores, and generated outcomes. Shared across non-null scenarios for each seed.',
            effect_log2_magnitudes=[-1.,1.],equivalent_log2_ratio=0.,
            semantics='Known expected normalized RNA fraction, 10000*q. For every eligible modelled gene q_mut/q_WT is exactly 2, .5 or 1 before sampling.',
            single_deletion='Own deleted gene probability is set to zero; reciprocal queried genes are distinct.',
            biological_model='Synthetic assay response matrix with assigned reciprocal effects, not a global causal network or proof of PaD mechanism.'),
        count_generator=dict(name='Beta expression fractions + complete multinomial RNA library',
            library='Sample actual full-endogenous UMI depths independently of latent fractions, then multiply by fixed depth factor. ideal_dense uses 20000 UMI/cell.',
            expression='For each gene and cell Q=c*Beta with c=1/(2*67), E(Q)=q and Var(Q)=phi*q^2 exactly; phi is WT moment estimate after subtracting Binomial sampling variance. Nonpositive estimates set to zero. Bounded support makes the full joint expression vector valid without clipping or rejection.',
            background='All 67 target genes plus one aggregate other-endogenous-RNA category sum to each actual generated cell library. Generate exact multinomial by sequential binomials; never divide by only target counts.',
            feasibility='Every gene Q<=1/(2*67), so total target Q<=.5 and background>=.5 by construction. Abort if a requested mean/variance is outside this support; no clipping or renormalization that changes expected q or effect labels.',
            ideal='Every readout q=.002 (20 CP10K), latent CV^2=.02; each WT and deletion group 400 cells; all measured.',
            unknown_WT='Four zero-WT readouts borrow independent detectable WT q/phi solely as latent simulated genes, then are masked as unobservable in every empirical scenario; no claim to recover their real expression.',
            missing='Additional ceil(.1*n_observable) complete readouts masked independently in missing scenario; all corresponding claims stay in the 1544-claim family.',
            dependence='One shared WT per gene within each family, and one common full-library vector per simulated genotype; multiple pair tests share these data.'),
        prior_real_data_access='Only already-revealed Control WT raw counts, full-library depths and genotype cell counts. No cross-gene deletion expression effects or model predictions used.',
        metrics=['one_way_reference_coverage','conditional_reference_accuracy','wrong_direction_rate','false_direction_on_nondirectional_truth',
            'false_effect_claim_rate','false_equivalence_claim_rate','effect_recall','equivalence_recall','family_any_false_claim',
            'missing_claim_fail_safe','seed-level_Monte_Carlo_uncertainty'],
        acceptance=dict(ideal_mean_direction_coverage_min=.95,ideal_conditional_accuracy_min=.99,
            missing_readout_supported_claims_max=0,
            note='Other scenarios are descriptive. Ten family replicates cannot certify 5% familywise error; all-null family error gets exact binomial interval.'),
        old_real_trial_seal_sha256=sha(OLD/'protocol/prediction_seal.json'))
    (ROOT/'simulation_protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    dependencies=[Path(__file__),ROOT/'simulation_protocol.json',ROOT/'pair_identity_and_cell_counts.csv',ROOT/'calibration_WT_and_coverage.npz',ROOT/'WT_marginal_calibration.csv',ROOT/'run_reference_simulation.py']
    for p in dependencies:
        if not p.is_file():raise RuntimeError('Missing pre-seal code: '+str(p))
    seal=dict(sealed_utc=datetime.now(timezone.utc).isoformat(),simulation_results_accessed=False,
        files={str(p.relative_to(ROOT)):sha(p) for p in dependencies},
        original_reference_sha256=protocol['fixed_reference']['source_script_sha256'],
        original_real_trial_seal_sha256=protocol['old_real_trial_seal_sha256'])
    (ROOT/'simulation_protocol_seal.json').write_text(json.dumps(seal,indent=2)+'\n')
    print(json.dumps(dict(n_pairs=len(n),n_genes=len(names),zero_WT_readouts=names[q==0].tolist(),
        WT_library_quantiles=np.quantile(lib[wt],[0,.1,.5,.9,1]).tolist(),
        WT_mean_cp10k_quantiles=np.quantile(q[q>0]*1e4,[0,.1,.5,.9,1]).tolist(),
        latent_CV2_quantiles=np.quantile(phi[q>0],[0,.1,.5,.9,1]).tolist(),
        protocol_sha256=sha(ROOT/'simulation_protocol.json'),seal_sha256=sha(ROOT/'simulation_protocol_seal.json')),indent=2))


if __name__=='__main__':main()
