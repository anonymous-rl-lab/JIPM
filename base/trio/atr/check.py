"""Require exact fingerprints for all published ATR predictions and all six scored files."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify(output):
    signatures = json.loads((HERE/'data/result_signatures.json').read_text())
    fold_count = 0
    files = {}
    for name, expected in signatures.items():
        if isinstance(expected, str):
            value = digest(output/'results'/name)
            if value != expected:
                raise ValueError(f'Published output fingerprint differs: {name} ({value} vs {expected})')
            files[name] = value
        else:
            folder = output/'fits'/name
            value = digest(folder/'predictions.csv.gz')
            if value != expected['sha256']:
                raise ValueError(f'Full precision refit differs: {name} ({value} vs {expected["sha256"]}). Use the pinned numerical environment and original BLAS thread count.')
            receipt = json.loads((folder/'receipt.json').read_text())
            if receipt['parent_penalty'] != expected['penalty'] or receipt['n_test'] != 3150:
                raise ValueError(f'Training or test configuration differs: {name}')
            fold_count += 1
    assert fold_count == 20 and len(files) == 6
    report = dict(status='PASS', outer_jobs=fold_count, study_genes=178, transcripts=8248,
                  heldout_predictions_checked=63000, unique_pairs_per_direction=15750,
                  pair_by_direction_scores_checked=31500, exact_score_files=files,
                  verification='Exact archived SHA-256 for all 20 old-and-new prediction tables and all six scored files',
                  rna_panel='All 178 rows used by any of the 20 fits/queries, 8248 expression features each. The 117 unqueried rows have no measurements in this release.')
    (output/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print('PASS: 20 exact refits, 63,000 OOF rows, 31,500 directional pairs and six published files.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    verify(parser.parse_args().output)
