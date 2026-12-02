"""Build or expand the exact RNA rows read by the published two-direction ATR panel."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd


def signature(array):
    return sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def compact(source, measured_genes, destination):
    destination = Path(destination)
    with np.load(source, allow_pickle=False) as z:
        gene_ids = z['gene_ids']
        indexes = np.flatnonzero(np.isin(gene_ids, list(measured_genes)))
        assert len(indexes) == len(measured_genes) == 178
        kept = {key: z[key] for key in ['gene_ids', 'control_mean', 'num_cells_filtered', 'target_transcript_indices']}
        kept['used_row_indices'] = indexes
        kept['used_expression'] = z['X'][indexes].copy()
        metadata = dict(original_npz_sha256=sha256(Path(source).read_bytes()).hexdigest(),
                        original_shape=list(z['X'].shape),
                        fields={name:signature(value) for name, value in kept.items()})
        np.savez_compressed(destination / 'rna_used.npz', **kept)
        (destination / 'rna_source.json').write_text(json.dumps(metadata, indent=2)+'\n')


def expand(compact_directory, destination, splits, eligible_table):
    metadata = json.loads((compact_directory/'rna_source.json').read_text())
    with np.load(compact_directory/'rna_used.npz', allow_pickle=False) as z:
        arrays = {name:z[name] for name in metadata['fields']}
    for name, value in arrays.items():
        if signature(value) != metadata['fields'][name]:
            raise ValueError(f'RNA input fingerprint mismatch: {name}')
    indexes = arrays.pop('used_row_indices')
    used = arrays.pop('used_expression')
    measured_genes = set(arrays['gene_ids'][indexes])
    rows = pd.read_csv(eligible_table, usecols=['row_id','hgnc_a','hgnc_b']).set_index('row_id')
    for split in sorted(splits.glob('r*_f*.json')):
        ids = json.loads(split.read_text())['universe']
        if set(np.unique(rows.loc[ids].to_numpy())) != measured_genes:
            raise ValueError(f'Fold requires genes outside the fixed RNA panel: {split.name}')
    # Preserve the original row indices and transform dimensions used by PCA/BLAS.
    # Rows outside all fitting and query sets are explicitly marked as unobserved.
    full = np.full(metadata['original_shape'], np.nan, dtype=used.dtype)
    full[indexes] = used
    arrays['X'] = full
    np.savez(destination, **arrays)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description='Create the release panel from the complete published RNA source.')
    parser.add_argument('--source',required=True,type=Path)
    parser.add_argument('--eligible',required=True,type=Path)
    parser.add_argument('--split',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    arg=parser.parse_args()
    rows=pd.read_csv(arg.eligible,usecols=['row_id','hgnc_a','hgnc_b']).set_index('row_id')
    identifiers=json.loads(arg.split.read_text())['universe']
    compact(arg.source,set(np.unique(rows.loc[identifiers].to_numpy())),arg.out)
