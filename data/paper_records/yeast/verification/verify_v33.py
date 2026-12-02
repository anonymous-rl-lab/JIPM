#!/usr/bin/env python3
"""Current-manuscript, preserved-science, numeric and whole-package checks.
No new fitting. --deep additionally regenerates all source and J summaries.
"""
from pathlib import Path
import hashlib,json,re,subprocess,sys,math,os
from anonymity_check import scan_tree
from claim_guard import assess
from test_anonymity_check import run_tests as anonymity_tests
import numpy as np
import pandas as pd
import fitz
from scipy.stats import norm
from sklearn.metrics import roc_auc_score
R=Path(__file__).resolve().parents[1]; checks={}
REPORT_DIR=R/'verification' if '--write-report' in sys.argv else R/'rerun_results/verification'
REPORT_DIR.mkdir(parents=True,exist_ok=True)
def check(name,value):
    checks[name]=bool(value)
    print(('PASS ' if value else 'FAIL ')+name)

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def flat(s):return re.sub(r'\s+',' ',s)
base=json.loads((R/'verification/BASELINE_PRESERVATION.json').read_text())
m=(R/'main.tex').read_text();s=(R/'supplement.tex').read_text()
block=m[m.index(r'\section{A mechanism'):m.index(r'\section{Experiments:')]
check('theory_section_byte_identical_to_v30',hashlib.sha256(block.encode()).hexdigest()==base['theory_section_sha256'])
for fn in ['main.tex','supplement.tex']:
    env=[hashlib.sha256(x.group().encode()).hexdigest() for x in re.finditer(r'\\begin\{(theorem|lemma|corollary|proposition|proof)\}.*?\\end\{\1\}',(R/fn).read_text(),re.S)]
    check(fn+'_all_theorem_and_proof_environments_preserved',env==base['theory_envs'][fn])
for rel,digest in {**base['figures'],**base['frozen_inputs']}.items():check('preserved_'+rel,(R/rel).exists() and sha(R/rel)==digest)
# Independent arithmetic checks on the retained simulation and panel ledgers.
t=pd.read_csv(R/'evidence/executed/formal_summary.csv');b1=t[(t.family=='joint')&(t.scenario=='B1')]
c=math.sqrt(math.log(1200)/8192);r=math.sqrt(.5**2+(2-.5*.5)**2/(1-.5**2));lo=(norm.cdf(-.5)+norm.cdf(-r))/2
check('120_frozen_fits',len(t)==120 and set(t.seed)=={17,29,43} and set(t.n)=={4096})
check('nine_B1_independent_test_certificates',len(b1)==9 and np.all(b1.errors/4096+c<lo))
check('sharp_floor_01636120164',abs(lo-.163612016427753)<1e-10)
check('worst_upper_00953371444',abs(float((b1.errors/4096+c).max())-.0953371443924437)<1e-10)
check('minimum_gap_00682748720',abs(lo-float((b1.errors/4096+c).max())-.0682748720353093)<1e-10)
for family,want in [('PaD',611),('A_match',613),('A_rbf',606),('P_only',597),('D_only',501)]:
    d=pd.read_csv(R/f'evidence/scc/scc_predictions/{family}_costanzo.csv')
    # direction score for Costanzo is already an antisymmetric fitted margin.
    score=d['direction'] if 'direction' in d else d['score']
    label=d['target'] if 'target' in d else d['label']
    check(f'Costanzo_{family}_{want}',int((np.sign(score)==(2*label-1)).sum())==want)
# Record-level attribution and the pre-defined direction/support decomposition.
co=pd.read_csv(R/'evidence/evidence_Costanzo.csv')
pa=np.sign(co.V4_direction.to_numpy());am=np.sign(co.A_match_direction.to_numpy());yy=2*co.target.to_numpy()-1
check('Costanzo_653_agreements',int((pa==am).sum())==653)
check('Costanzo_1_vs3_disagreements',int(((pa==yy)&(am!=yy)).sum())==1 and int(((am==yy)&(pa!=yy)).sum())==3)
for path in sorted((R/'evidence/scc/scc_predictions').glob('*_jonikas*.csv')):
    q=pd.read_csv(path)
    check(path.stem+'_d_u_identity',np.allclose(q.direction,(q.score-q.reverse_score)/2,atol=1e-10,rtol=0) and np.allclose(q.score,q.direction+q.support,atol=1e-10,rtol=0))
ex=pd.read_csv(R/'evidence/external/jonikas/results/pair_predictions.csv')
for name in ['PD_frozen','A_match','A_rbf','svm_17','xgboost_17','catboost_17','catboost_29','catboost_43','Red_original_42','Red_original_43','Red_original_44']:
    ff=ex[name].to_numpy();dd=np.empty(len(ex));uu=np.empty(len(ex))
    for _,ix in ex.groupby('pair',sort=False).groups.items():
        a,b=list(ix);dd[a]=(ff[a]-ff[b])/2;dd[b]=-dd[a];uu[a]=uu[b]=(ff[a]+ff[b])/2
    check(name+'_paired_d_u',np.allclose(ff,dd+uu,atol=1e-10,rtol=0))
    check(name+'_shared_u_exact',all(uu[list(ix)[0]]==uu[list(ix)[1]] for _,ix in ex.groupby('pair',sort=False).groups.items()))

# Main and appendix must link every numbered appendix section.
si=0;sub=0;known=set()
for line in s.splitlines():
    if line.startswith(r'\section{'):si+=1;sub=0;known.add('S'+str(si))
    elif line.startswith(r'\subsection{'):sub+=1;known.add(f'S{si}.{sub}')
check('thirteen_appendix_sections',si==13)
refs=set(re.findall(r'(?<![A-Za-z])S(?:1[0-3]|[1-9])(?:\.\d+)?\b',m+s))
check('all_appendix_section_pointers_exist',refs<=known)
main_refs=set(re.findall(r'(?<![A-Za-z])S(1[0-3]|[1-9])(?:\.\d+)?\b',m))
for aa,bb in re.findall(r'S(\d+)--S(\d+)',m):main_refs.update(str(i) for i in range(int(aa),int(bb)+1))
check('main_links_all_appendix_sections',set(map(int,main_refs))==set(range(1,14)))
# Cited references resolve, including textual capitalized citations.
bibkeys=set(re.findall(r'@\w+\{([^,]+),',(R/'references.bib').read_text()))
used={k for group in re.findall(r'\\[cC]ite[pt](?:\[[^]]*\])?\{([^}]+)\}',m+s) for k in group.split(',')}
check('all_citations_resolve',used<=bibkeys)
check('all_bibliography_entries_cited',bibkeys<=used)
# PDFs, version identity and scientific page boundary.
pdfs={stem:fitz.open(R/f'PaD_{stem}_v33.pdf') for stem in ['Main','Appendix']}
comb=fitz.open(R/'PaD_Paper_v33_Combined.pdf')
check('combined_page_count',len(comb)==len(pdfs['Main'])+len(pdfs['Appendix']))
end_pages=[i+1 for i,p in enumerate(pdfs['Main']) if 'each contribution attached to its retained context' in flat(p.get_text())]
check('scientific_text_ends_by_page9',len(end_pages)==1 and end_pages[0]<=9)
abstract=m.split(r'\begin{abstract}',1)[1].split(r'\end{abstract}',1)[0]
check('abstract_210_to225_words',210<=len(re.sub(r'\\\w+|[{}$]',' ',abstract).split())<=225)
check('abstract_no_direction_count',all(x not in abstract for x in ['18/21','21/21','three directions']))
check('abstract_no_V_ranking_claim',all(x not in abstract for x in ['focal double-response','improve ranking','predominantly']))
check('primary_M_is_SH_to_SMH','SH$\\to$SMH as the primary M contrast' in m)
for term in ['ceiling','not training order','[-0.0118,0.0830]','[-0.0019,0.0395]','[-0.0184,0.1001]','[-0.0046,0.0408]']:
    check('main_scope_'+term,term in m)
check('M_block_not_entire_D','An invariant M block does not make the complete D invariant' in m)
check('AI_statement_unchanged','AI tools assisted with language polishing, data verification, and formatting checks.' in m)
check('responsibility_and_verification_restored','take responsibility' in m and 'not proof correctness by itself' in m)
# Readable exports must retain attribution, mathematical subjects and whole content.
md=(R/'PaD_Main_v33.md').read_text();sd=(R/'PaD_Appendix_v33.md').read_text()
check('markdown_Hessel_Lee_subject',bool(re.search(r'Hessel and Lee.*?study the same source-additive class',md)) and 'Jack Hessel' in md.split('## References',1)[-1] and 'Lillian Lee' in md.split('## References',1)[-1])
check('markdown_Theorem1_subject','Theorem 1 and the certification of Section' in md)
check('markdown_no_unresolved_tokens',all(x not in md+sd for x in ['CITATIONPROTECTED','RENDEREDELEMENT','reference-type=']))
check('anonymous_only_tex_source',r'\ifanon' not in m+s and r'\else' not in m+s)
# Generic scanner has no author-specific strings in the distribution.
# The private screen is optional for third-party builds and explicitly reported
# as skipped when no external terms are supplied; skipped never means passed.
private_path=os.environ.get('PAD_PRIVATE_ANON_TERMS')
if '--private-terms' in sys.argv:
    private_path=sys.argv[sys.argv.index('--private-terms')+1]
anon=scan_tree(R,Path(private_path) if private_path else None)
scanned=anon['text_or_pdf_files_scanned'];hits=anon['matched_files']
check('anonymous_source_structure',anon['structural_passed'])
if private_path:check('external_private_identity_screen',anon['private_identity_passed'])
for name,ok in anonymity_tests().items():check('identity_regression_'+name,ok)
check('no_archival_draft_snapshots',not any(p.suffix in {'.pdf','.md'} and re.search(r'_v(?:[1-9]|1\d|2\d|30|31|32)(?:\D|$)',p.name) for p in R.rglob('*') if p.is_file() and 'rerun_results' not in p.parts))
claim_result=assess(R)
check('restored_claim_guard',claim_result['passed'])
(REPORT_DIR/'claim_guard_results.json').write_text(json.dumps(claim_result,indent=2)+'\n')
(REPORT_DIR/'anonymity_results.json').write_text(json.dumps(anon,indent=2)+'\n')
if not claim_result['passed']:print(json.dumps(claim_result,indent=2))
# Preserve the complete numerical evidence and every frozen experimental program.
science=json.loads((R/'verification/SCIENCE_PRESERVATION.json').read_text())
check('all_unchanged_science_files',all((R/k).is_file() and sha(R/k)==v for k,v in science['sha256'].items()))
# Preserve displayed equations and table bodies; only the current verifier path changes edition.
structure_spec=json.loads((R/'verification/EQUATION_TABLE_PRESERVATION.json').read_text())
structure=structure_spec['files']
def normalize_documentary_table(text):
    for new,old in structure_spec['documentation_replacements_v33']:
        text=text.replace(new,old)
    return text
for fn,want in structure.items():
    text=(R/fn).read_text()
    eq=[hashlib.sha256(x.group().encode()).hexdigest() for x in re.finditer(r'\\begin\{(equation\*?|align\*?)\}.*?\\end\{\1\}',text,re.S)]
    tab=[hashlib.sha256(normalize_documentary_table(x.group()).encode()).hexdigest() for x in re.finditer(r'\\begin\{tabularx\}.*?\\end\{tabularx\}',text,re.S)]
    check(fn+'_all_displayed_equations_preserved',eq==want['equations'])
    check(fn+'_all_table_bodies_preserved',tab==want['table_bodies'])
check('current_verifier_documentation_paths', 'verification/verify_v31.py' not in s and r'verification/verify\_v31.py' not in s and 'verification/verify_v33.py' in s)
# Known editorial residue is excluded from the scientific prose, not from the
# provenance ledger, which intentionally retains withdrawal history.
residue=['Three reviews of earlier editions','against this paper\'s own interest','This corrects an earlier reading','newly integrated statistical code','not only a sign check','by this revision','fixed hardening protocol']
for i,phrase in enumerate(residue):check('editorial_residue_absent_'+str(i+1),phrase not in m+s)
# Public software links are intentionally included; local author screening does not
# certify linked pages. Verify live URI annotations rather than only displayed text.
archive_url='https://doi.org/10.5281/zenodo.22859777'
toolkit_url='https://pypi.org/project/pad-causal/0.1.1/'
for key,text in [('main_tex',m),('appendix_tex',s),('main_markdown',md),('appendix_markdown',sd)]:
    check(key+'_archive_DOI_link',archive_url in text)
    check(key+'_pinned_toolkit_link',toolkit_url in text)
    check(key+'_actual_install_command','python -m pip install pad-causal==0.1.1' in text)
    check(key+'_no_distribution_placeholder','<distribution>' not in text)
check('no_withheld_software_claim','withheld for review' not in m+s and 'withheld distribution' not in m+s)
rep=m.split(r'\section*{Reproducibility statement}',1)[1].split(r'\section*{Ethics statement}',1)[0]
check('reproducibility_statement_uses_archive_not_GitHub','github.com' not in rep and archive_url in rep and toolkit_url in rep)
for key,doc in [('main',pdfs['Main']),('appendix',pdfs['Appendix']),('combined',comb)]:
    uris={ln.get('uri') for page in doc for ln in page.get_links() if ln.get('uri')}
    check(key+'_clickable_archive',archive_url in uris)
    check(key+'_clickable_toolkit',toolkit_url in uris)
software=json.loads((R/'SOFTWARE_RELEASE.json').read_text())
check('software_manifest_matches_manuscripts',software['repository_archive']['url']==archive_url and software['python_toolkit']['url']==toolkit_url and software['python_toolkit']['version']=='0.1.1')
check('wording_isolate_not_used_for_unmatched_control','isolate the contribution of the channel-specific terms' not in m)
check('no_orphan_verifier_sentence','A separate deterministic verifier using' not in s)
check('no_obsolete_single_channel_main_table_pointer',"The main table's two same-rule single-channel rows" not in s)
check('no_nonexistent_companion_pointer',r'EXPERIMENT\_COMPANION.json' not in s and 'EXPERIMENT_COMPANION.json' not in s)

# Light verifier regenerates all claimed intervals, rather than just checking signs.
if '--deep' in sys.argv:
    result=subprocess.run([sys.executable,str(R/'experiments/code/verify_stored_results.py'),'--report',str(REPORT_DIR/'source_statistics_checks.json')],capture_output=True,text=True)
    check('all_source_and_J_statistics_regenerated',result.returncode==0)
    if result.returncode:print(result.stdout,result.stderr)
# Layout logs are available on builds; no stale log is required for distribution.
for fn in ['main','supplement']:
    log=R/f'{fn}.log'
    if log.exists():
        txt=log.read_text(errors='replace');check(fn+'_no_overfull_boxes','Overfull' not in txt);check(fn+'_no_unresolved_references','undefined' not in txt.lower())
report={'edition':'v33','passed':all(checks.values()),'failure_count':sum(not x for x in checks.values()),'check_count':len(checks),'checks':checks,'anonymity_text_or_PDF_files_scanned':scanned,'anonymity_hits':hits,'private_identity_screen':anon['private_identity_screen'],'claim_guard_check_count':claim_result['check_count'],'claim_guard_failure_count':claim_result['failure_count'],'main_pages':len(pdfs['Main']),'appendix_pages':len(pdfs['Appendix']),'combined_pages':len(comb),'scientific_end_pages':end_pages,'verification_scope':'source preservation, numerical reproduction, export/layout and anonymity; not independent external validation or automated proof verification'}
(REPORT_DIR/'v33_verification_results.json').write_text(json.dumps(report,indent=2)+'\n')
if '--write-report' in sys.argv:
    (R/'PAPER_AUDIT.json').write_text(json.dumps({k:v for k,v in report.items() if k!='checks'},indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k!='checks'},indent=2))
if not report['passed']:raise SystemExit(1)
