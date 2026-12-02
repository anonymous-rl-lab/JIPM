"""Export compact results of the native Hsp12 replays and verify against archival originals."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
import pandas as pd

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ['work','history-work','proxy-audit','out']: ap.add_argument('--'+name,type=Path,required=True)
    args=ap.parse_args()
    out=args.out/'native'
    out.mkdir(parents=True,exist_ok=True)
    w=args.work; sw=args.history_work/'static144'; pw=args.history_work/'proxy524'
    if not all(x['exit']==0 for x in json.loads((w/'receipt.json').read_text()).values()):
        raise ValueError('Native refit failed.')
    z={
        'hsp36_pairs':w/'hsp36/hsp36/results/all_36_relations.csv',
        'hsp36_metrics':w/'hsp36/hsp36/results/joint_metrics.csv',
        'hsp56_pairs_and_36_revisit':w/'hsp56/hsp56/results/all_92_pairs.csv',
        'hsp56_metrics':w/'hsp56/hsp56/results/selected_table.csv',
        'hsp144_historical_budget':w/'hsp144/hsp144/results/budget_metrics.csv',
        'hsp144_historical_primary_calls':w/'hsp144/hsp144/results/primary_pair_calls.csv',
        'hsp144_measured_decoder_metrics':w/'decoder/decoder_refit/results/metrics.csv',
        'hsp144_measured_decoder_calls':w/'decoder/decoder_refit/results/decisions.csv',
        'hsp144_static_pair_count':sw/'hsp_blind/results/rebuilt/paired_objective_summary.csv',
        'hsp144_static_pair_calls':sw/'hsp_new/results/pair_predictions.csv',
        'hsp144_known_endpoint_calls':sw/'hsp_conditional/results/pair_endpoint_ledger.csv',
        'hsp144_known_endpoint_metrics':sw/'hsp_conditional/results/summary.csv',
        'hsp524_repeat_reference_coverage':pw/'primary513/evaluation/reference_coverage.csv',
        'hsp524_repeat_pair_ledger':pw/'primary513/evaluation/pair_ledger.csv',
        'hsp524_repeat_summary':pw/'primary513/evaluation/paired_results.csv'}
    for name,path in z.items():
        pd.read_csv(path).to_csv(out/(name+'.csv.gz'),index=False,compression={'method':'gzip','mtime':0})
    receipt=json.loads((w/'receipt.json').read_text())
    expected_proxy=json.loads((args.proxy_audit/'next_pad_pilot/verified_sha256.json').read_text())
    if len(expected_proxy)!=12:
        raise ValueError('Expected twelve frozen reference tables.')
    for relative, expected_digest in expected_proxy.items():
        if hashlib.sha256((pw/relative).read_bytes()).hexdigest()!=expected_digest:
            raise ValueError('Rebuilt proxy table differs: ' + relative)
    seen=pd.read_csv(sw/'hsp_new/results/pair_predictions.csv')
    assert len(seen)==144
    base=sw/'hsp_blind/results/rebuilt/paired_objective_summary.csv'
    base=pd.read_csv(base).query("model=='A' and objective=='pair_count'").set_index('group')
    assert (base.loc[['all','switch','stable'],'both_correct'].values == [99,5,94]).all()
    hsp99=json.loads((sw/'hsp_new/results/summary.json').read_text())
    assert hsp99['beta_zero']==144 
    for name,path in [('static_training_isolation',sw/'hsp_blind/results/isolation_check.json'),('static_conditional_replay',sw/'hsp_new/results/summary.json'),('native_decoder_check',w/'decoder/report.json'),('proxy524_readout_rebuild',pw/'replay_notes.json')]:
        jt=json.loads(path.read_text())
        if 'stages' in jt:
            # Retain checks and portable metadata. Runtime paths point to scratch.
            jt={k:v for k,v in jt.items() if k not in ['stages','branches']}
        (out/(name+'.json')).write_text(json.dumps(jt,indent=2)+'\n')
    (out/'native_receipt.json').write_text(json.dumps(dict(native=receipt,proxy_verified_stored_paired_tables=12,summary_files=len(z),blind_panel_original_99_refit=True,neural_arm_provenance='stored scores only; new Hsp12 transfer fits the statistical A/pair_count model'),indent=2)+'\n')
if __name__=='__main__': main()
