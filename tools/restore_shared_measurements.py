"""Restore the measured inputs shared across the manuscript's scientific studies."""
from pathlib import Path

if __package__:
    from .dmso_delta import convert
    from .restore_atr_rna import restore
else:
    from dmso_delta import convert
    from restore_atr_rna import restore


DMSO_SHA256 = {
    2022: 'd9df788b0d02d297f863876e100f96130a67683eccaa3d163a82df1c5c604432',
    2023: 'dfe6c28c252f88a1d3543987dcd419a1960eda7bc25b09376b960e9a4a731839',
}


def restore_shared_measurements(root):
    root = Path(root)
    canonical = root / 'studies/correspondence/parpi/data'
    restore(canonical / 'shared/gene_expression.npz', root / 'data/atr_rna',
            root / 'base/trio/atr/data/rna_used.npz')
    output = root / 'studies/parpi_supplement/recent/full/inputs'
    for year, expected in DMSO_SHA256.items():
        convert(year, canonical / 'matched', root / f'data/parpi_dmso/dmso_delta_{year}.xz',
                output / f'dmso_{year}.xz', expected)


if __name__ == '__main__':
    restore_shared_measurements(Path(__file__).resolve().parents[1])
