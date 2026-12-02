"""Offline v39 evidence audit, from stored relation scores and source files.

No model fitting, threshold selection, or reference-label imputation occurs.
Historical aggregate-only results are identified separately from row-level
recomputations. Hash seals establish file identity, not independent validation.
"""
from pathlib import Path
import argparse, csv, hashlib, importlib.util, json, math, subprocess, sys, tempfile
import numpy as np
import pandas as pd
from scipy.special import ndtr
from sklearn.metrics import roc_auc_score

# Keep the immutable historical source trees free of newly written bytecode.
sys.dont_write_bytecode=True

PAPER=Path(__file__).resolve().parents[1]
REP=PAPER/'Reproducibility'
CORE=REP/'core'
CHECKS=[]

def native(x):
    if isinstance(x,np.generic): return x.item()
    if isinstance(x,Path): return str(x)
    raise TypeError(type(x).__name__)

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def check(name,value,expected=None,atol=0):
    if expected is None:
        assert bool(value),name
    elif atol:
        np.testing.assert_allclose(value,expected,rtol=0,atol=atol,err_msg=name)
    else:
        assert value==expected,(name,value,expected)
    CHECKS.append({'check':name,'value':value,'expected':expected,'absolute_tolerance':atol})

def table(rel):
    return pd.read_csv(CORE/rel,keep_default_na=False,float_precision='round_trip')

def js(rel): return json.loads((CORE/rel).read_text())
def sign(x,eps=1e-8):
    a=np.asarray(x);return np.where(np.abs(a)<=eps,0,np.sign(a)).astype(int)

def paired(reference,actual,truth,mask=None):
    reference=np.asarray(reference);actual=np.asarray(actual);truth=np.asarray(truth)
    mask=np.ones(len(truth),dtype=bool) if mask is None else np.asarray(mask,dtype=bool)
    return {'n':int(mask.sum()),'repairs':int((mask&(reference!=truth)&(actual==truth)).sum()),
      'harms':int((mask&(reference==truth)&(actual!=truth)).sum())}

def integrity():
    m=json.loads((REP/'CORE_SOURCE_MANIFEST.json').read_text())
    for r in m['files']:
        check('SHA256 '+r['file'],sha(REP/r['file']),r['sha256'])
    # Preserve the original verification boundary too, without amending its manifest.
    for line in (CORE/'PaD_source_data/SHA256SUMS').read_text().splitlines():
        h,f=line.split('  ',1);check('Legacy SHA256 '+f,sha(CORE/'PaD_source_data'/f),h)
    return {'source_entries_checked':len(m['files']),'archives':m['source_archives']}

def original_core(out):
    spec=importlib.util.spec_from_file_location('archived_verify',CORE/'PaD_source_data/verify.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    # Run the original scientific checks unchanged after their original hash checks.
    transitions,yeast=mod.development_yeast()
    old={'simulation':mod.simulation(),'yeast':yeast,'costanzo47':mod.costanzo(),
         'Hsp12':mod.hsp12(),'background_panels':mod.background_panels(),'human_RNA':mod.human()}
    transitions.to_csv(out/'legacy_jonikas_annotated_transitions.csv')
    return old

def b1(out):
    config=js('PaD_source_data/models/configs/mechanism.json')
    p=next(x for x in config['scenarios'] if x['id']=='B1')
    a,b,rho=[p[k] for k in ('a','b','rho')]
    maha=math.sqrt((a*a+b*b-2*rho*a*b)/(1-rho*rho))
    floor=float((ndtr(-abs(a))+ndtr(-maha))/2)
    correction=math.sqrt(math.log(1200)/(2*4096));rows=[]
    for f in sorted((CORE/'PaD_source_data/models/reference/mechanism/formal').glob('B1_*/test_predictions.csv.gz')):
        d=pd.read_csv(f,float_precision='round_trip');wrong=np.sign(d.joint_score-d.joint_reverse)!=d.Y
        check(f.parent.name+' per-row wrong flags',bool(np.array_equal(wrong,d.joint_wrong)))
        check(f.parent.name+' N',len(d),4096)
        rows.append({'fit':f.parent.name,'n':len(d),'errors':int(wrong.sum()),'error_rate':float(wrong.mean()),'risk_upper':float(wrong.mean()+correction),'sharp_additive_floor':floor})
    check('B1 number of formal fits',len(rows),9)
    check('B1 analytic sharp floor',floor,0.1636120164,1e-10)
    check('B1 worst risk bound',max(r['risk_upper'] for r in rows),0.09533714438413697,1e-12)
    check('B1 all finite-sample upper bounds below floor',all(r['risk_upper']<floor for r in rows))
    pd.DataFrame(rows).to_csv(out/'B1_recomputed_certificate.csv',index=False)
    d=table('PaD_source_data/figures/plot_data/fig1c_interface_ablation.csv')
    check('Interface seed total',int(d.test_n.sum()),12288)
    check('Interface additive D errors from archived seed summaries',int(d.errors_D.sum()),3762)
    check('Interface additive Dplus errors from archived seed summaries',int(d.errors_D_plus.sum()),0)
    # The independent interface execution is not the B1 certificate batch.
    return {'sharp_floor':floor,'hoeffding_correction':correction,'worst_upper':max(r['risk_upper'] for r in rows),
      'minimum_separation':floor-max(r['risk_upper'] for r in rows),'fits':rows,
      'interface_ablation':{'verification_level':'historical seed summaries only; instance records and fitter not recovered',
      'n':12288,'A_D_errors':3762,'A_D_error_rate':3762/12288,'A_Dplus_errors':0,
      'joint_D_rate_reported_rounded':0.05900,'joint_Dplus_rate_reported_rounded':0.0,
      'source':'core/provenance/PaD_Appendix_v36.md Table S26'}}

def measured_models(out):
    rows=[];by={}
    expected={'PaD':(611,.8811143505021056,.8448331713637836,20),'A_match':(613,.8276643990929706,.7142857142857143,16),
      'A_rbf':(606,.8109815354713313,.6781665046971169,16),'P_only':(597,.6767087787495951,.5636540330417882,11),
      'D_only':(501,.8344671201814058,.7136378360868156,16),'J':(607,.8756073858114674,.8513119533527697,21)}
    for model,want in expected.items():
        if model=='J':
            c=table('PaD_source_data/yeast/experiments/results/joint_control/costanzo_J_predictions.csv').rename(columns={'label':'target','F':'score','d':'direction'})
            j=table('PaD_source_data/yeast/experiments/results/joint_control/jonikas_J_predictions.csv').rename(columns={'label':'target','F':'score','d':'direction'})
        else:
            c=table(f'PaD_source_data/yeast/evidence/scc/scc_predictions/{model}_costanzo.csv')
            j=table(f'PaD_source_data/yeast/evidence/scc/scc_predictions/{model}_jonikas.csv')
        # Strict signs: an unresolved margin is never counted correct merely because y=0.
        correct=int((np.sign(c.direction)==2*c.target-1).sum());fauc=roc_auc_score(j.target,j.score);dauc=roc_auc_score(j.target,j.direction)
        known=j.target.eq(1);ncorrect=int((j.loc[known,'direction']>0).sum());ties=int((j.loc[known,'direction']==0).sum())
        check(model+' Costanzo strict correct',correct,want[0]);check(model+' Jonikas F AUC',fauc,want[1],1e-12)
        check(model+' Jonikas d AUC',dauc,want[2],1e-12);check(model+' known21 correct',ncorrect,want[3])
        check(model+' Jonikas ordered records',len(j),168);check(model+' Jonikas unordered pairs',j.pair.nunique(),84)
        rows.append({'model':model,'Costanzo_n':len(c),'Costanzo_correct':correct,'Costanzo_ties':int((c.direction==0).sum()),
          'Jonikas_F_AUC':fauc,'Jonikas_d_AUC':dauc,'Jonikas_known_correct':ncorrect,'Jonikas_known_ties':ties,'Jonikas_known_n':21,'verification':'saved relation scores recomputed'})
        by[model]=c.set_index(['a','b']).sort_index()
    ca=by['A_match'];cp=by['PaD'];check('Costanzo paired alignment',bool(ca.index.equals(cp.index)))
    both=paired(np.sign(ca.direction),np.sign(cp.direction),2*ca.target-1)
    check('Costanzo PaD versus A repairs',both['repairs'],1);check('Costanzo PaD versus A harms',both['harms'],3)
    check('Costanzo same decisions',int((np.sign(ca.direction)==np.sign(cp.direction)).sum()),653)
    pd.DataFrame(rows).to_csv(out/'main_measured_model_table.csv',index=False)
    s=table('PaD_source_data/yeast/experiments/results/paper_source_predictions.csv');sr=[]
    for before,after,label in [('SH','SMH','metadata on SH'),('SHVB','FULL','metadata on full context'),('SMHB','FULL','focal double values on full context')]:
        sr.append({'contrast':label,'before':before,'after':after,'delta_F_AUC':roc_auc_score(s.label,s[after+'_F'])-roc_auc_score(s.label,s[before+'_F']),
          'delta_d_AUC':roc_auc_score(s.label,s[after+'_d'])-roc_auc_score(s.label,s[before+'_d']),
          'known_correct_before':int((s.loc[s.label==1,before+'_d']>0).sum()),'known_correct_after':int((s.loc[s.label==1,after+'_d']>0).sum())})
    check('Source metadata SH delta d',sr[0]['delta_d_AUC'],.1801101392938128,1e-12)
    check('Source metadata full delta d',sr[1]['delta_d_AUC'],.0174927113702625,1e-12)
    check('Source focal double delta d',sr[2]['delta_d_AUC'],.0213799805636541,1e-12)
    pd.DataFrame(sr).to_csv(out/'measured_source_contrasts.csv',index=False)
    return {'models':rows,'Costanzo_PaD_vs_A':both,'source_contrasts':sr,
      'scope':'historical development panels; Jonikas 63 unannotated unordered pairs are not known reverse directions'}

def statistical(out):
    d=table('statistical_v2/primary_predictions.csv.gz');check('Statistical primary N',len(d),10240)
    check('Statistical unique relations',d.relation_id.nunique(),10240);check('Statistical fit replicates',d.groupby(['encoder_fold','replicate_seed']).ngroups,10)
    correct={}
    for model,want in [('AJ_v2',10240),('B_additive',9427),('J_tuned',10240),('AJ_lambda_only',10240),('P_tuned',7741),('D_tuned',7630),('AJ_old_recipe',7780),('PaD_old_recipe',9276)]:
        s=sign(d[model+'_score']);check('Stat '+model+' stored sign',bool(np.array_equal(s,d[model+'_sign'])))
        correct[model]=int((s==d.truth).sum());check('Stat '+model+' correct',correct[model],want)
    check('Statistical locked gate threshold',js('statistical_v2/confirmation/summary.json')['gate_threshold'],0)
    # tau=0 policy changes only opposite signs; here it equals AJ everywhere.
    switch=(d.AJ_v2_sign*d.B_additive_sign==-1)
    actual=np.where(switch,d.AJ_v2_sign,d.B_additive_sign)
    check('Statistical policy flags',bool(np.array_equal(switch,d.switch)))
    check('Statistical policy equals AJ',bool(np.array_equal(actual,d.AJ_v2_sign)))
    v=paired(d.B_additive_sign,actual,d.truth)
    check('Statistical repairs',v['repairs'],813);check('Statistical harms',v['harms'],0)
    pflip=(sign(d.P_read_actual)*sign(d.P_read_mean_D_raw)==-1)&(d.P_read_actual.abs()>=d.raw_P_read_reference_guard)&(d.P_read_mean_D_raw.abs()>=d.raw_P_read_reference_guard)
    check('Statistical fixed-path guarded P flips',int(pflip.sum()),2499)
    check('Statistical guarded P stored flags',bool(np.array_equal(pflip,d.guarded_P_read_flip)))
    pg=paired(sign(d.P_read_mean_D_raw),sign(d.P_read_actual),d.truth,pflip)
    check('Statistical fixed P-read repairs',pg['repairs'],2499);check('Statistical fixed P-read harms',pg['harms'],0)
    check('Statistical source/final shift identity',float(np.max(abs((d.AJ_v2_score-d.mean_D_raw_score)-(d.P_read_actual-d.P_read_mean_D_raw))))<1e-10)
    per=d.assign(policy=actual,correct=actual==d.truth).groupby(['encoder_fold','replicate_seed']).agg(n=('relation_id','size'),correct=('correct','sum'),switches=('switch','sum'))
    per.to_csv(out/'statistical_primary_runs.csv')
    return {'n':len(d),'correct':correct,'policy':v,'fixed_path_P_read':pg,
      'scope':'simulator-family confirmation; selected AJ, pure J, and lambda-only revision all perfect; not a PaD-exclusive architectural effect'}

def scm(out):
    d=table('scm/confirmation_predictions.csv.gz');check('SCM condition records',len(d),11580)
    lock=js('scm/frozen_confirmation_gate.json');check('SCM locked tau',lock['threshold'],.05)
    expected={'none':(1925,3691,3699,3682,1803,46),'hidden_P_context':(1905,1982,1984,1976,878,807),'symmetric_D':(1921,1905,1912,1925,9,5)}
    results={};rows=[]
    worlds=None
    for control,g in d.groupby('control',sort=False):
        check('SCM '+control+' N',len(g),3860);check('SCM '+control+' unique worlds',g.pair_id.nunique(),3860)
        ids=g.sort_values('pair_id')[['pair_id','truth']].reset_index(drop=True)
        if worlds is None: worlds=ids
        else:check('SCM '+control+' reuses primary worlds',bool(ids.equals(worlds)))
        check('SCM '+control+' new seeds',sorted(g.seed.unique().tolist()),lock['planned_confirmation_seeds'])
        for model in ['AJ','B_star','J']:
            check('SCM '+control+' '+model+' score sign',bool(np.array_equal(sign(g['score_'+model]),g['sign_'+model])))
        gate=(sign(g.score_AJ)*sign(g.score_B_star)==-1)&(g.score_AJ.abs()>=lock['threshold'])
        check('SCM '+control+' recomputed gate',bool(np.array_equal(gate,g.newflip)))
        policy=np.where(gate,g.sign_AJ,g.sign_B_star);v=paired(g.sign_B_star,policy,g.truth)
        got=(int((g.sign_B_star==g.truth).sum()),int((g.sign_AJ==g.truth).sum()),int((g.sign_J==g.truth).sum()),int((policy==g.truth).sum()),v['repairs'],v['harms'])
        check('SCM '+control+' counts',got,expected[control])
        check('SCM '+control+' integer gain identity',got[3]-got[0],v['repairs']-v['harms'])
        results[control]={'n':3860,'A_correct':got[0],'AJ_correct':got[1],'J_correct':got[2],'policy_correct':got[3],
          'policy_changes':int(gate.sum()),'repairs':v['repairs'],'harms':v['harms'],'gain_pp':100*(v['repairs']-v['harms'])/3860}
        rows.append({'control':control,**results[control]})
        if control=='none':
            check('SCM baseline max changed magnitude small',float(g.loc[gate,'score_B_star'].abs().max())<.01431)
            check('SCM across-model versus within-model overlap',int((gate&g.guarded_D_read_background_flip).sum()),52)
    pd.DataFrame(rows).to_csv(out/'SCM_policy_counts.csv',index=False)
    return results

def fixed_path(out):
    d=table('scm_joint_audit/relation_probes.csv.gz');check('SCM probe records',len(d),23160)
    guard=js('scm_joint_audit/train_only_guards.json')['guards'];rows=[];groups={}
    expects={'AJ':{'read':(1028,1000,28),'final':(1029,1009,20),'both':(918,899,19)},
      'J':{'read':(1050,1023,27),'final':(1048,1028,20),'both':(943,924,19)}}
    for (control,model),m in d.groupby(['control','model'],sort=False):
        check(f'Probe {control} {model} N',len(m),3860)
        check(f'{control} {model} exact path sum',float(np.max(abs(m.full_actual-m.P_read_actual-m.D_read_actual)))<1e-10)
        check(f'{control} {model} same-operation increment',float(np.max(abs((m.full_actual-m.full_mean_P_raw)-(m.D_read_actual-m.D_read_mean_P_raw))))<1e-10)
        check(f'{control} {model} stored read guard',bool(np.allclose(m.D_read_guard_value,guard[model]['D_read_actual'],atol=1e-14,rtol=0)))
        check(f'{control} {model} stored final guard',bool(np.allclose(m.full_guard_value,guard[model]['full_actual'],atol=1e-14,rtol=0)))
        read=(sign(m.D_read_actual)*sign(m.D_read_mean_P_raw)==-1)&(m.D_read_actual.abs()>=m.D_read_guard_value)&(m.D_read_mean_P_raw.abs()>=m.D_read_guard_value)
        final=(sign(m.full_actual)*sign(m.full_mean_P_raw)==-1)&(m.full_actual.abs()>=m.full_guard_value)&(m.full_mean_P_raw.abs()>=m.full_guard_value)
        check(f'{control} {model} read flags',bool(np.array_equal(read,m.guarded_D_read_flip)))
        check(f'{control} {model} final flags',bool(np.array_equal(final,m.guarded_final_flip)))
        for label,mask in [('read',read),('final',final),('both',read&final)]:
            before=sign(m.D_read_mean_P_raw) if label=='read' else sign(m.full_mean_P_raw)
            after=sign(m.D_read_actual) if label=='read' else sign(m.full_actual)
            v=paired(before,after,m.truth,mask)
            if control=='none':check(model+' same-operation '+label,tuple(v[k] for k in ('n','repairs','harms')),expects[model][label])
            if control=='symmetric_D':check(model+' symmetric D '+label+' no guarded event',v['n'],0)
            rows.append({'control':control,'model':model,'event':label,'denominator':3860,**v})
        # Same-sign modulation can change the final direction without source reversal.
        same=(sign(m.D_read_actual)==sign(m.D_read_mean_P_raw))&(sign(m.D_read_actual)!=0)
        raw_final=sign(m.full_actual)*sign(m.full_mean_P_raw)==-1
        same_raw=paired(sign(m.full_mean_P_raw),sign(m.full_actual),m.truth,same&raw_final)
        both_source_guard=(m.D_read_actual.abs()>=m.D_read_guard_value)&(m.D_read_mean_P_raw.abs()>=m.D_read_guard_value)
        same_guarded=paired(sign(m.full_mean_P_raw),sign(m.full_actual),m.truth,same&final&both_source_guard)
        if control=='none':
            check(model+' raw same-sign modulation repairs',same_raw['repairs'],101 if model=='AJ' else 87)
            check(model+' raw same-sign modulation harms',same_raw['harms'],5 if model=='AJ' else 4)
            check(model+' fully guarded same-sign modulation',tuple(same_guarded[k] for k in ('n','repairs','harms')),(4,4,0))
        groups[control+'_'+model]={'raw_same_sign_modulation':same_raw,'fully_guarded_same_sign_modulation':same_guarded,
          'max_same_increment_error':float(np.max(abs((m.full_actual-m.full_mean_P_raw)-(m.D_read_actual-m.D_read_mean_P_raw))))}
    pd.DataFrame(rows).to_csv(out/'SCM_same_operation_events.csv',index=False)
    return {'events':rows,'modulation':groups,'scope':'fixed-function diagnostic; the same 3860 worlds repeated for controls and models; J counterpart is descriptive'}

def donors(out):
    # Re-evaluate the frozen model on the prepared inputs. The original program
    # enforces its precomputation hashes and never fits or chooses hyperparameters.
    with tempfile.TemporaryDirectory(prefix='pad_v39_donor_replay_') as tmp:
        destination=Path(tmp)/'results'
        subprocess.run([sys.executable,str(CORE/'jonikas_background/run_background_references.py'),'--out',str(destination)],check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        for name in ['known21_reference_scores.csv','observed15_reference_scores.csv','all_ordered_reference_scores.csv','donor_selections.csv','summary_counts.csv']:
            original=table('jonikas_background/results/'+name)
            replay=pd.read_csv(destination/name,keep_default_na=False,float_precision='round_trip')
            pd.testing.assert_frame_equal(original,replay,check_exact=False,atol=1e-10,rtol=0)
            check('Frozen donor inference replay '+name,True)
    d=table('jonikas_background/results/known21_reference_scores.csv');check('Donor known score rows',len(d),210)
    check('Jonikas donor path sum',float(np.max(abs(d.d_actual-d.P_read_actual-d.D_read_fixed)))<1e-10)
    check('Jonikas donor same-operation increment',float(np.max(abs((d.d_actual-d.d_reference)-(d.P_read_actual-d.P_read_reference))))<1e-10)
    refs=['actual','mean','mean_RMS','global_observed_medoid','local_status_5_medoid']
    expected={('PaD','all21'):[20,14,13,14,20],('J','all21'):[21,13,15,14,21],('PaD','observed15'):[14,10,9,11,14],('J','observed15'):[15,10,12,11,15]};rows=[]
    for model in ['PaD','J']:
        for stratum in ['all21','observed15']:
            g=d[d.model.eq(model) & (d.double_observed if stratum=='observed15' else True)]
            for ref,want in zip(refs,expected[(model,stratum)]):
                m=g[g.reference==ref];n=15 if stratum=='observed15' else 21
                check(f'Donor {model} {stratum} {ref} N',len(m),n)
                actual=sign(m.d_actual);before=sign(m.d_reference);correct=int((before==1).sum());v=paired(before,actual,np.ones(n))
                check(f'Donor {model} {stratum} {ref} correct',correct,want)
                check(f'Donor {model} {stratum} {ref} repair flags',v['repairs'],int(m.repair_reference_to_actual.sum()))
                check(f'Donor {model} {stratum} {ref} harm flags',v['harms'],int(m.harm_reference_to_actual.sum()))
                rows.append({'model':model,'stratum':stratum,'reference':ref,'n':n,'reference_correct':correct,'actual_correct':int((actual==1).sum()),'repairs':v['repairs'],'harms':v['harms']})
    m=d[d.model.eq('PaD')&d.double_observed&d.reference.eq('global_observed_medoid')]
    f=(sign(m.d_actual)*sign(m.d_reference)==-1)
    p=(sign(m.P_read_actual)*sign(m.P_read_reference)==-1)&(m.P_read_actual.abs()>=m.P_read_guard)&(m.P_read_reference.abs()>=m.P_read_guard)
    check('Jonikas measured15 global PaD joint guarded source/final relation',m.loc[f&p,['a','b']].to_records(index=False).tolist(),[('DIE2','ALG6')])
    pd.DataFrame(rows).to_csv(out/'Jonikas_background_counts.csv',index=False)
    return {'rows':rows,'replay':'frozen-model inference and all donor selections reconstructed; no fitting',
      'scope':'fixed-model training-donor diagnostic on historical annotations; software context replacement, not a physical intervention'}

def decoder(out):
    d=table('decoder/results/decisions.csv');rows=[];by={}
    expected={('A','legacy_ratio'):(106,17,89),('A','nested_logistic'):(109,19,90),('A','absolute_margin'):(111,20,91),('A','native_signs'):(109,28,81),
      ('J','legacy_ratio'):(107,17,90),('J','nested_logistic'):(110,19,91),('J','absolute_margin'):(113,21,92),('J','native_signs'):(109,28,81)}
    for (model,dec),m in d.groupby(['model','decoder']):
        hit=m.rate_pred.eq(m.rate_y)&m.duration_pred.eq(m.duration_y)
        check('Decoder '+model+' '+dec+' flags',bool(np.array_equal(hit,m.correct)))
        got=(int(hit.sum()),int((hit&m.true_switch).sum()),int((hit&~m.true_switch).sum()))
        check('Decoder '+model+' '+dec+' counts',got,expected[(model,dec)])
        rows.append({'model':model,'decoder':dec,'n':len(m),'both_correct':got[0],'switch_correct':got[1],'stable_correct':got[2],'called_switches':int(m.called_switch.sum())})
        by[(model,dec)]=m.assign(hit=hit).set_index(['a','b']).sort_index()
    for model in ['A','J']:
        a=by[(model,'legacy_ratio')]
        for dec,expected_pair in [('nested_logistic',(6,3) if model=='J' else (5,2)),('absolute_margin',(6,0) if model=='J' else (7,2))]:
            b=by[(model,dec)];check('Decoder alignment',bool(a.index.equals(b.index)))
            check('Decoder '+model+' '+dec+' repair/harm',(int((~a.hit&b.hit).sum()),int((a.hit&~b.hit).sum())),expected_pair)
    pd.DataFrame(rows).to_csv(out/'Hsp12_decoder_counts.csv',index=False)
    return {'rows':rows,'scope':'historical development; focal double curves are inputs; no independent prediction of unmeasured interventions'}

def real_attempts(out):
    d=table('real386/evaluation/primary_all_pairs.csv');check('Real386 unique relations',d.pair_id.nunique(),386)
    check('Real386 complete direction references',int(d.resolved.sum()),0)
    check('Real386 prespecified AJ C_D events',int(d.AJ_C_D.sum()),5)
    # Do not score False accuracy flags when the reference is unresolved.
    q=table('real23/model_development/PRIMARY_continuous_AJ_all23_frozen_predictions.csv');check('Real23 unique',q.pair_id.nunique(),23)
    raw=(sign(q.final_actual)*sign(q.final_mean_P_raw)==-1);read=sign(q.D_read_actual)*sign(q.D_read_mean_P_raw)==-1
    check('Real23 raw final changes',int(raw.sum()),0);check('Real23 raw D-read changes',int(read.sum()),0)
    check('Real23 final/read increment identity',float(np.max(abs((q.final_actual-q.final_mean_P_raw)-(q.D_read_actual-q.D_read_mean_P_raw))))<1e-10)
    fam=table('real23/integrated_results/predeclared92_claim_family_combined.csv');check('Real23 Holm family size',len(fam),92)
    order=np.argsort(fam.raw_p.to_numpy(),kind='stable');p=fam.raw_p.to_numpy()[order]
    adj=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p));back=np.empty(len(p));back[order]=adj
    check('Real23 Holm recalculation',float(np.max(abs(back-fam.Holm92_p)))<1e-12)
    check('Real23 qualified Holm claims',int((back<.05).sum()),0)
    comp=table('real23/integrated_results/first3_independent_direction_components.csv')
    check('Real23 focal pairs inspected',comp.pair_id.nunique(),3)
    check('Real23 complete references in released three',int((comp.equivalence_Holm92_p<.05).sum()),0)
    return {'real386':{'n':386,'predefined_events':5,'complete_references':0,'accuracy':None},
      'real23':{'n':23,'raw_final_changes':0,'raw_D_read_changes':0,'focal_pairs_inspected':3,'Holm_family_size':92,'qualified_claims':0,'accuracy':None},
      'scope':'unscoreable under the frozen complete-reference criteria; undefined accuracy is not zero accuracy'}

def old_checkpoint(out):
    c=table('old_checkpoint/all_predefined_context_cases.csv')
    p=table('old_checkpoint/context_case_probes.csv.gz')
    m=c.merge(p[['observation_id','d_actual','d_mean_D_raw','d_mean_D_RMS']],on='observation_id',validate='one_to_one')
    g=m[m.AJ_C_D];check('Old checkpoint conditional records',len(g),228)
    check('Old checkpoint distinct pairs within events',g.pair_id.nunique(),198)
    v=paired(sign(g.d_mean_D_raw),sign(g.d_actual),g.truth)
    check('Old checkpoint repairs',v['repairs'],17);check('Old checkpoint harms',v['harms'],211)
    return {**v,'distinct_relations_in_events':198,'scope':'old frozen checkpoint in a separate forward-simulator branch; repeated conditions, not 228 independent worlds; not superseded by relabeling as v2'}

def external_baselines(out):
    c=table('external_v36/costanzo/results/pair_predictions.csv')
    j=table('external_v36/jonikas/results/pair_predictions.csv')
    check('Recovered v36 external Costanzo rows',len(c),657)
    check('Recovered v36 external Jonikas rows',len(j),168)
    check('Recovered v36 external Jonikas pairs',j.pair.nunique(),84)
    check('Recovered v36 external Jonikas annotated rows',int(j.label.eq(1).sum()),21)
    idx={(a,b):i for i,(a,b) in enumerate(zip(j.a,j.b))}
    check('External Jonikas unique ordered identities',len(idx),168)
    rev=np.array([idx[(b,a)] for a,b in zip(j.a,j.b)])
    check('External Jonikas reciprocal mapping involution',bool(np.array_equal(rev[rev],np.arange(len(j)))))
    want_c={'svm_17':602,'xgboost_17':604,'xgboost_29':604,'xgboost_43':604,'catboost_17':604,'catboost_29':603,'catboost_43':606}
    want_j={'svm_17':(.7607709750566893,.6713637836086817,16),
      'xgboost_17':(.6572724327826369,.6870748299319728,16),
      'catboost_17':(.706511175898931,.6802721088435373,17),
      'catboost_29':(.6812439261418853,.6780045351473922,15),
      'catboost_43':(.764172335600907,.6812439261418852,16),
      'Red_original_42':(.7518626498218335,.6601878846776805,17),
      'Red_original_43':(.6942014901198574,.6070618723679948,15),
      'Red_original_44':(.7159054097829607,.6213151927437641,15)}
    rows=[]
    for name in dict.fromkeys([*want_c,*want_j]):
        row={'run':name,'Costanzo_n':None,'Costanzo_correct':None,'Costanzo_ties':None,'Costanzo_AUC':None,
          'Jonikas_ordered_n':None,'Jonikas_F_AUC':None,'Jonikas_d_AUC':None,'Jonikas_known_correct':None,'Jonikas_known_ties':None,
          'verification':'recomputed from recovered original v36 per-relation predictions; no model refit'}
        if name in want_c:
            correct=int((np.sign(c[name])==2*c.target-1).sum())
            check('External '+name+' Costanzo strict correct',correct,want_c[name])
            row.update(Costanzo_n=len(c),Costanzo_correct=correct,Costanzo_ties=int(c[name].eq(0).sum()),Costanzo_AUC=float(roc_auc_score(c.target,c[name])))
        if name in want_j:
            f=j[name].to_numpy();d=(f-f[rev])/2
            check('External '+name+' antisymmetric d',float(np.max(abs(d+d[rev])))<1e-12)
            fauc=float(roc_auc_score(j.label,f));dauc=float(roc_auc_score(j.label,d))
            known=j.label.eq(1);correct=int((d[known]>0).sum());ties=int((d[known]==0).sum())
            wf,wd,wc=want_j[name]
            check('External '+name+' Jonikas F AUC',fauc,wf,1e-12)
            check('External '+name+' Jonikas d AUC',dauc,wd,1e-12)
            check('External '+name+' Jonikas known21 correct',correct,wc)
            row.update(Jonikas_ordered_n=len(j),Jonikas_F_AUC=fauc,Jonikas_d_AUC=dauc,Jonikas_known_correct=correct,Jonikas_known_ties=ties)
        rows.append(row)
    check('External Costanzo XGBoost17 vs29 identical',bool(np.array_equal(c.xgboost_17,c.xgboost_29)))
    check('External Costanzo XGBoost17 vs43 identical',bool(np.array_equal(c.xgboost_17,c.xgboost_43)))
    # Cross-check recovered frozen PaD scores against the original replay layer.
    for panel,x,targetcol in [('costanzo',c,'target'),('jonikas',j,'label')]:
        old=table(f'PaD_source_data/yeast/evidence/scc/scc_predictions/PaD_{panel}.csv').set_index(['a','b']).sort_index()
        recovered=x.set_index(['a','b']).sort_index()
        check('Recovered external '+panel+' identity alignment',bool(old.index.equals(recovered.index)))
        check('Recovered external '+panel+' labels agree',bool(np.array_equal(old.target,recovered[targetcol])))
        check('Recovered external '+panel+' frozen PaD agrees',float(np.max(abs(old.score-recovered.PD_frozen)))<1e-10)
    pd.DataFrame(rows).to_csv(out/'external_baselines_recomputed.csv',index=False)
    obsolete=out/'historical_external_baselines_reported.csv'
    if obsolete.exists():obsolete.unlink()
    return {'models':rows,'verification_level':'relation-level replay from recovered v36 predictions; F-to-d reciprocity reconstruction',
      'scope':'historical development and prespecified seed comparisons, not new model training; Réd is a phenotype-only reference with a different supervision budget; missing panel/seed cells remain undefined'}

def historical_reports(out):
    text=(CORE/'provenance/PaD_Appendix_v36.md').read_text()
    for fragment in ['| 17 | 0.2949 | **0.0000** | 0.0564 | 0.0000 |','| Mean | 0.30615 | **0.00000** | 0.05900 | 0.00000 |',
      '| PaD | 0.881114 | 0.415364 | 0.866213 | 0.423045 |',
      '| $A_{\\mathrm{match}}$ | 0.827664 | 0.328082 | 0.585358 | 0.154137 |']:
        check('Historical report exact source fragment '+fragment,fragment in text)
    return {'Dplus_Jonikas_F_AUC':{'PaD':[.881114,.866213],'A_match':[.827664,.585358],'A_rbf':[.810982,.748785]},
      'verification_level':'historical aggregate reports checked against source text, not rerun fits or recovered instance records'}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=REP/'verified_v39')
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    results={'status':'PASS','mode':'offline saved-output recomputation; no fitting or new experiments',
      'integrity':integrity(),'original_unchanged_checks':original_core(a.out),'B1_and_interface':b1(a.out),
      'measured_development':measured_models(a.out),'statistical_confirmation':statistical(a.out),
      'SCM_confirmation':scm(a.out),'fixed_path_context':fixed_path(a.out),'Jonikas_donors':donors(a.out),
      'Hsp12_decoder':decoder(a.out),'independent_attempts':real_attempts(a.out),'old_checkpoint_failure':old_checkpoint(a.out),
      'external_baselines':external_baselines(a.out),'historical_reports':historical_reports(a.out)}
    results['check_count']=len(CHECKS)
    (a.out/'verified_endpoints_v39.json').write_text(json.dumps(results,indent=2,default=native)+'\n')
    (a.out/'checks_v39.json').write_text(json.dumps(CHECKS,indent=2,default=native)+'\n')
    print(json.dumps({'status':'PASS','checks':len(CHECKS),'output':str(a.out),'model_training_performed':False,'new_biological_experiments':False},indent=2))

if __name__=='__main__':main()
