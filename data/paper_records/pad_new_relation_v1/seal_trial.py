"""Seal input identities, all predictions, probes and analysis rules before Y."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).resolve().parent


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    dest=ROOT/'protocol/prediction_seal.json'
    if dest.exists():
        raise RuntimeError('Refuse to replace a trial seal.')
    audit=ROOT/'audit_independent_inputs/independent_nomination_input_prediction_audit.json'
    if not audit.exists():
        raise RuntimeError('Independent input and prediction audit is required.')
    paths=[
        'protocol/pre_reference_inputs_and_predictions_manifest.json',
        'protocol/access_and_condition_lock_v1.json', 'protocol/evaluation_protocol.json',
        'predictions/frozen_predictions.csv','predictions/frozen_conditions.csv','predictions/frozen_probes.csv',
        'predictions/retained_new_inputs.npz','predictions/pre_reference_prediction_summary.json',
        'nomination/nominees_frozen.csv','nomination/actual_DMA30_records_frozen.csv',
        'nomination/additional_history_identity_exclusion.csv', 'nomination/nonmatching_allele_records_excluded.csv',
        'nomination/all_same_fold_eligibility.csv','nomination/new_candidate_eligibility.csv',
        'gse274661/reference_control.py','gse274661/reference_protocol.json',
        'gse274661/reference_preunblinding_freeze.json',
        'audit_independent_inputs/independent_nomination_input_prediction_audit.json',
        'prepare_and_freeze_new_predictions.py','evaluate_frozen_reference.py','verify_trial_seal.py','seal_trial.py'
    ]
    reference=json.loads((ROOT/'gse274661/reference_preunblinding_freeze.json').read_text())
    result=dict(created_utc=datetime.now(timezone.utc).isoformat(),
        purpose='Freeze new-relationship predictions AND predeclared context conditions before first nominated RNA access.',
        nominees_path='../nomination/nominees_frozen.csv',
        nominees_sha256=sha(ROOT/'nomination/nominees_frozen.csv'),
        prediction_path='../predictions/frozen_predictions.csv',
        prediction_sha256=sha(ROOT/'predictions/frozen_predictions.csv'),
        reference_protocol_sha256=sha(ROOT/'gse274661/reference_protocol.json'),
        reference_script_sha256=sha(ROOT/'gse274661/reference_control.py'),
        source_matrix_sha256=reference['source_matrix_sha256'],allowed_sample='GSM8454314',
        primary_candidate='AJ', primary_condition='AJ_C_D',primary_comparators=['A_match','A_rbf'],
        primary_delta_log2=.5, numerical_zero=1e-8,
        no_nominated_new_RNA_outcomes_accessed=True,
        bound_files={rel:sha(ROOT/rel) for rel in paths})
    assert result['reference_protocol_sha256']==reference['reference_protocol_sha256']
    assert result['reference_script_sha256']==reference['reference_script_sha256']
    dest.write_text(json.dumps(result,indent=2)+'\n')
    from verify_trial_seal import verify
    verify(dest)
    print(json.dumps(dict(seal_path=str(dest),sha256=sha(dest),created_utc=result['created_utc'])))


if __name__=='__main__':
    main()
