#!/usr/bin/env python3
"""Seal the external-study analysis after input-only feasibility, before labels."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, itertools, json
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'protocol'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def rank_key(value,kind):return hashlib.sha256(('PaD_PARPi_external_20261128_v1|'+kind+'|'+value).encode()).hexdigest()

def main():
    if (OUT/'experiment_protocol.json').exists():raise SystemExit('Protocol already sealed; append an amendment, never overwrite.')
    OUT.mkdir(parents=True,exist_ok=True)
    genes=pd.read_csv(ROOT/'parp_data/rna/candidate_primary_genes.csv')
    assert len(genes)==374 and genes.hgnc_id.is_unique
    ids=sorted(genes.hgnc_id,key=lambda g:rank_key(g,'gene'))
    held=set(ids[:round(.2*len(ids))]);genes['gene_role']=genes.hgnc_id.map(lambda g:'strict_holdout' if g in held else 'learning')
    genes.to_csv(OUT/'initial_gene_split.csv',index=False)
    pairs=[]
    for a,b in itertools.combinations(sorted(ids),2):
        n=int(a in held)+int(b in held)
        group='strict_gene_test' if n==2 else 'bridge_secondary_only' if n==1 else 'learning_pool'
        pairs.append({'hgnc_a':a,'hgnc_b':b,'pair_id':a+'|'+b,'group':group})
    learning=sorted([p for p in pairs if p['group']=='learning_pool'],key=lambda p:rank_key(p['pair_id'],'pair'))
    ntr=int(.7*len(learning));ndev=int(.15*len(learning))
    for i,p in enumerate(learning):p['group']='train' if i<ntr else 'development' if i<ntr+ndev else 'primary_pair_test'
    frame=pd.DataFrame(sorted(pairs,key=lambda p:(p['hgnc_a'],p['hgnc_b'])))
    frame.insert(0,'row_id',range(len(frame)));frame.to_csv(OUT/'initial_pair_split.csv',index=False)
    inputs={}
    for p in [ROOT/'raw/PARPi_download_manifest.json',ROOT/'raw/RNA_HGNC_download_manifest.json',
              ROOT/'parp_data/rna/extraction_manifest.json',ROOT/'parp_data/rna/candidate_primary_genes.csv',
              ROOT/'parp_data/t0_2023/t0_qc_audit.json',ROOT/'parp_data/t0_2022/t0_qc_audit.json',
              OUT/'initial_gene_split.csv',OUT/'initial_pair_split.csv']:
        inputs[str(p.relative_to(ROOT))]=sha(p)
    protocol={
      'name':'PaD independent PARPi study and published external baselines v1',
      'created_utc':datetime.now(timezone.utc).isoformat(),
      'status':'Analysis and finite candidate grids fixed after RNA/T0-only feasibility; no model fit or held-out drug-double numeric scoring. Local protocol, not externally registered.',
      'source_study':{'GEO':'GSE284018','paper_doi':'10.1101/2023.08.19.553986','publication_status':'bioRxiv preprint; formal journal publication not verified','primary_batch':'2023','secondary_batch':'2022','primary_RNA_source':'Replogle K562 GWPS Cell 2022, file 35773217'},
      'historical_context':{'ATR':'Existing v40 ATR scores are historically exposed. This is a different screen, drug and study, with the same K562 background and RNA resource.','supervision_update':'Use v3 target-repeat training labels for other training combinations; earlier v1 source-repeat supervision is not claimed unchanged.','matched_subset':'Old 103/78 shared genes are secondary only; the full RNA-qualified PARPi cohort is primary.'},
      'question':'Predict an unseen drug-treated unordered double-perturbation endpoint in a partially measured independent PARPi screen; test competitive predictive utility of PaD against published matrix-completion families.',
      'cohort':{'RNA_min_filtered_cells':100,'RNA_initial_genes':374,'initial_pairs':len(frame),'initial_gene_holdout':len(held),'initial_groups':frame.group.value_counts().to_dict(),'mapping':'Approved HGNC or unique previous symbol; ambiguous symbols excluded','input_only_QC':'Unchanged ATR construct/layout/NTC thresholds; endpoint depletion never causes exclusion','gene_or_pair_reassignment_after_QC':False,'secondary_50_cell_cohort':'Not scored in this first run; not a fallback cohort'},
      'QC':{'construct_T0_min_each_rep':50,'pair_min_constructs':4,'pair_min_guides_each_gene':2,'pair_min_constructs_each_orientation':1,'single_min_constructs_each_guide':8,'single_min_distinct_NTC_each_guide':4,'single_min_constructs_each_orientation_each_guide':2,'NTC_min_constructs':20,'NTC_min_distinct_guides':4,'pseudocount':10,'additional_author_guide35_filter':'Record descriptively; not added to the unchanged ATR eligibility rule'},
      'outcome':{'formula':'Mean over the shared T0-qualified AB constructs of log2((NIRAP+10)/(T0+10)), minus the matching replicate NTC/NTC median log ratio','scale':'NTC-centered log-count change; not population-doubling-normalized gamma/tau and not an absolute growth rate','pair_aggregation':'Same construct set in both replicates and both endpoints','single_aggregation':'Within-guide mean of legal target/NTC constructs, then equal weight over both target guides'},
      'inputs':{'E':'All 8248 RNA source columns retained; fit imputation/PCA64 on training genes only; use the unchanged ATR FeatureBank molecular/quality/self/reciprocal representation','D':'Opposite-repeat DMSO_A, DMSO_B, DMSO_AB, NIRAP_A and NIRAP_B; no NIRAP_AB input','directions':[[1,2],[2,1]],'labels':'For each direction, only target-repeat train/development pair labels. Both labels of every evaluation pair remain absent from fitting files.'},
      'split':{'salt':'PaD_PARPi_external_20261128_v1','strict_gene_fraction':.2,'known_gene_pair_train_fraction':.7,'known_gene_pair_development_fraction':.15,'shared_between_batches_and_directions':True,'unit':'Complete unordered HGNC pair with all guides, orientations and both replicates','files':['initial_gene_split.csv','initial_pair_split.csv']},
      'selection':{'criterion':'Minimum development MSE, independently for each batch and input-to-target direction; report both directions','frozen_test_policy':'Create and hash all predictions and selected configurations before extracting any held-out NIRAP-double numeric targets','refit':'After selection, rebuild all fitted preprocessing on train+development, refit on the target-repeat labels, then predict evaluation pairs','seeds':{'main':20261128,'landmarks':20281128}},
      'PaD_and_internal_controls':{
        'unchanged_scientific_core':'ATR_v3/code/atr_core.py; chunked evaluation/linear algebra may be used only with numerical equivalence audit',
        'PCA':[64],'landmarks':1536,'E_inverse_bandwidth':.1,'D_inverse_bandwidth':1.,
        'source_additive_E_weights':[.1,.5,.9],'PaD_joint_weights':[.25,.75,1.],
        'ridge_alpha':[.0001,.001,.01,.1,1.,10.],
        'families':['PaD','strong_additive','ordinary_joint'],
        'capacity':'1536 landmarks per source for additive; 1536 total for joint/PaD',
        'tie_rule':'Lowest exact development MSE, then larger alpha, then canonical configuration JSON order',
        'ATR_locked_secondary':{'pca':64,'m':1536,'we':.1,'wd':1.,'t':.5,'rho':.75,'alpha':.01},
        'scope':'The exact ATR-selected configuration is retained; main competitive analysis additionally uses the sealed PARPi-development-only grid, never outer scores.'},
      'published_external_models':{
        'EMF':{'doi':'10.1093/bioinformatics/btaa818','commit':'f7a144812a2446a09b08a6a4b3abf624205b28e0','variants':['EMF-b','K-EMF-b'],'rank':[8,32,64],'effective_lambda':[.01,.1,1.,10.],'maxiter_selection':300,'maxiter_refit':600,'gtol':1e-6,'optimizer':'NumPy/SciPy L-BFGS-B port of the stated objective; not a claim of identical TF1 optimization trajectories','implementation_note':'Record published-code bias initialization and lambda scaling differences, and verify analytic gradients before real fitting'},
        'NGMC':{'doi':'10.1089/cmb.2014.0158','commit':'0ac02cdac02ee66a763f67d66159cbcba0254dab','rank':[12,60],'lambda_u_v':[.01,.1],'lambda_p':[.01,.1],'alpha':.05,'alpha_p':.001,'max_iter':300,'implementation':'Published Python3 translation of original update; train-only value scaling, inverse transform; original algorithm unchanged'},
        'side_information':'Predefined RNA/quality and legal single-functional gene representations; fold-local RNA preprocessing. K-EMF uses an RBF kernel on the concatenated standardized gene representation; NGMC uses nonnegative row-normalized RNA and functional similarity networks. No gene network is fit from held-out target interactions.',
        'external_forms':['raw_endpoint','natural_transport_residual'],
        'residual_definition':'Training residual = Y - [DMSO_AB + (NIRAP_A-DMSO_A) + (NIRAP_B-DMSO_B)] using only the opposite-repeat legal D. Inference adds the identical known offset back.',
        'selection_and_reporting':'Select each external family and raw/residual form on development only; retain both form winners and report the best external family frozen by development. Do not select the winner by evaluation scores.',
        'task_adaptation':'These are published real-valued GI matrix-completion families applied to a drug-double endpoint/residual. This is a new endpoint application, not reproduction of their yeast benchmark numbers or a claim of original raw GI-score equivalence.',
        'input_difference':'Matrix-completion families use gene identity/similarity and, in the residual arm, the same legal functional offset; their structure differs from PaD. No held-out target rows enter their matrices or graphs.'},
      'additional_controls':['natural_transport','train_only_linear_calibration_of_natural_transport','D_only_HGB with the same eight v40 configurations'],
      'evaluation':{'primary_group':'primary_pair_test','primary_batch':'2023','primary_metric':'MSE','primary_external_comparator':'Best external family/form by development MSE, frozen separately per direction','mandatory_contrasts':['PaD versus each published external family','PaD versus development-selected best external','PaD versus strong additive','PaD versus ordinary joint','PaD versus D-only HGB','ATR-locked PaD versus selected PaD'],'secondary_groups':['strict_gene_test','bridge_secondary_only','pre-existing matched-gene subset'],'secondary_batch':'2022 reported regardless of primary result','other_metrics':['MAE','Pearson','Spearman'],'bootstrap':{'draws':2000,'seed':20261130,'method':'Paired gene-node bootstrap: multiplicity_i*multiplicity_j, common weights across models and both directions','scope':'Conditional on the frozen fitted predictors; not an independent-pair or cross-laboratory uncertainty claim'},'working_success':'Retain the earlier >=5% MSE-gain working threshold and positive conditional interval relative to best legal comparator; direction consistency. Negative and null outcomes must be reported.'},
      'resources':{'kernel_jobs_concurrent':1,'numerical_threads_per_kernel_job':2,'matrix_jobs_may_run_in_small_memory_parallel':True,'no_cohort_or_capacity_reduction_in_response_to_test_scores':True},
      'inputs_sha256':inputs,
      'reporting':['This is computational reanalysis of existing real experiments, not a new wet-lab experiment.','PARPi data publication remains preprint; external algorithm papers are peer-reviewed.','No clinical efficacy, molecular causality, universal additive lower bound or unique PaD-superiority claim follows automatically.','No original release is edited and no paper result is replaced by this experiment before review.']}
    dump(OUT/'experiment_protocol.json',protocol)
    (OUT/'experiment_protocol.sha256').write_text(sha(OUT/'experiment_protocol.json')+'  experiment_protocol.json\n')
    print(json.dumps({'protocol_sha256':sha(OUT/'experiment_protocol.json'),'genes':len(genes),'pairs':len(frame),'groups':protocol['cohort']['initial_groups']},indent=2))

if __name__=='__main__':main()
