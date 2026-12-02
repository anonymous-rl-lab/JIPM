"""Package a completed ATR rerun, preserving all scientific and audit outputs."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import argparse
import hashlib
import json
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path,
                        default=ROOT.parent / 'PaD_ATR_v3_Stability_Release_20261128.zip')
    args = parser.parse_args()
    score = json.loads((ROOT / 'scoring/scoring_manifest.json').read_text())
    assert score['status'] == 'complete'
    for f in score['files']:
        assert digest(ROOT / 'scoring' / f['path']) == f['sha256'], f['path']
    expected = [f'r{r}_f{f}_D{d}_Y{3-d}'
                for r in range(2) for f in range(5) for d in (1, 2)]
    expected += ['historical_split_D1_Y2', 'historical_split_D2_Y1']
    assert all((ROOT / 'results' / j / 'completion.json').exists() for j in expected)
    for name in ('PaD_ATR_v3_Stability_Report_20261128.pdf',
                 'PaD_ATR_v3_Stability_Report_20261128.md', 'report_manifest.json'):
        assert (ROOT / 'report' / name).exists(), name
    for name in ('main_evidence.png', 'stability.png', 'factorial.png'):
        assert (ROOT / 'figures' / name).exists(), name
    ignored_names = {'README_REPRODUCE_DRAFT.md', 'SHA256SUMS.txt', 'package_manifest.json'}
    files = sorted(p for p in ROOT.rglob('*')
                   if p.is_file() and '__pycache__' not in p.parts
                   and p.suffix not in {'.pyc', '.tmp'} and p.name not in ignored_names)
    entries = [{'path': p.relative_to(ROOT).as_posix(), 'bytes': p.stat().st_size,
                'sha256': digest(p)} for p in files]
    manifest = {
        'status': 'complete_scored_release',
        'created_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        'completed_jobs': expected,
        'scientific_scope': 'Existing ATR real data; complete rerun and repeated internal held-out evaluation',
        'scoring_manifest_sha256': digest(ROOT / 'scoring/scoring_manifest.json'),
        'protocol_sha256': digest(ROOT / 'protocol/experiment_protocol_v3.json'),
        'notes': [
            'Failed numerical/resource attempts are retained under audit and are not scored as completed jobs.',
            'Original queue process failure remains documented; final task completion is reconciled separately.',
            'No raw RNA H5AD is required for fitting; official source and independent extraction instructions are provided.',
            'Files in this manifest exclude this manifest itself and SHA256SUMS to avoid circular hashes.'
        ],
        'file_count_excluding_manifest_and_checksums': len(entries),
        'uncompressed_bytes_excluding_manifest_and_checksums': sum(e['bytes'] for e in entries),
        'files': entries,
    }
    mf = ROOT / 'package_manifest.json'
    mf.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    files.append(mf)
    checksums = ROOT / 'SHA256SUMS.txt'
    checksums.write_text(''.join(f'{digest(p)}  {p.relative_to(ROOT).as_posix()}\n'
                                for p in sorted(files)))
    files.append(checksums)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix('.zip.tmp')
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED, compresslevel=4) as z:
        for p in sorted(files):
            z.write(p, 'PaD_ATR_v3_Stability_Release/' + p.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None, 'ZIP CRC verification failed'
    tmp.replace(args.output)
    print(json.dumps({'status': 'complete', 'path': str(args.output.resolve()),
                      'bytes': args.output.stat().st_size, 'sha256': digest(args.output),
                      'archive_members': len(files), 'completed_jobs': len(expected)}, indent=2))


if __name__ == '__main__':
    main()
