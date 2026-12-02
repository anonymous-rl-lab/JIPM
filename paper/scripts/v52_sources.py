"""Resolve the 47 manuscript source files from the release's shared storage."""
import csv
import hashlib
import json
from pathlib import Path
from contextlib import ExitStack
import tarfile
import sys

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'studies/parpi_supplement'))
from data_files import frozen_gzip

def source_records(paper=HERE):
    with (paper / 'source_crosswalk.tsv').open(encoding='utf-8', newline='') as stream:
        records = list(csv.DictReader(stream, delimiter='\t'))
    if len(records) != 47 or len({r['paper_path'] for r in records}) != 47:
        raise ValueError('Expected 47 distinct v52 source members')
    return records


def byte_source_paths(paper=HERE):
    """Locate manuscript members retained byte for byte in the release."""
    return {Path(row['paper_path']): paper.parent / row['repository_path']
            for row in source_records(paper) if row['storage'] == 'bytes'}


def manuscript_data(stage=None):
    records = source_records()
    for row in records:
        source = ROOT / row['repository_path']
        if row['storage'] == 'restore_gzip':
            content = frozen_gzip(Path(row['paper_path']).name)
        elif row['storage'] == 'bytes':
            content = source.read_bytes()
        else:
            raise ValueError(f"Unknown storage mode for {row['paper_path']}")
        if hashlib.sha256(content).hexdigest() != row['sha256']:
            raise ValueError(f"v52 source hash mismatch: {row['paper_path']}")
        if stage is not None:
            dest = stage / row['paper_path']
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(content)
    return len(records)

def stage_legacy_inputs(stage):
    archives = {}
    with ExitStack() as stack:
        for row in json.loads((HERE / 'data/si_plot_inputs.json').read_text()):
            source = ROOT / row['repository_path']
            if 'tar_member' in row:
                if source not in archives:
                    archives[source] = stack.enter_context(tarfile.open(source, 'r:xz'))
                archive = archives[source]
                member = archive.getmember(row['tar_member'])
                if not member.isfile():
                    raise ValueError(f"Expected a regular file: {member.name}")
                with archive.extractfile(member) as stream:
                    content = stream.read()
            else:
                content = source.read_bytes()
            if hashlib.sha256(content).hexdigest() != row['sha256']:
                raise ValueError(f"SI source hash mismatch: {row['historical_path']}")
            destination = stage / row['historical_path']
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(content)
