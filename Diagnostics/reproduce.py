"""Recalculate correspondence sensitivity and error correction from sealed test predictions."""
import argparse
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
FIELDS = ['study','input_rep','partition','pair_id','rms','observed','pred_sync','pred_ind']
NUMERIC_FIELDS = ['rms','observed','pred_sync','pred_ind']


def read_original(atr_path, parpi_path):
    atr = pd.read_csv(atr_path, float_precision='round_trip')
    parpi = pd.read_csv(parpi_path, float_precision='round_trip')
    for d, direction in ((atr, 'input_rep'), (parpi, 'rep')):
        if not (d[direction] + d['target_rep'] == 3).all():
            raise ValueError("Unexpected replicate pairing")
    atr = atr.rename(columns={'pred_independent':'pred_ind','score':'rms'}).assign(study='ATR')
    parpi['study'] = 'PARPi '+parpi.year.astype(str)
    parpi = parpi.rename(columns={'rep':'input_rep'}).assign(partition=0)
    input_df = pd.concat([atr[FIELDS], parpi[FIELDS]], ignore_index=True)
    return input_df.sort_values(FIELDS[:4], ignore_index=True)


def save_compact(d, path):
    arrays = {}
    for k in ('study','pair_id'):
        categories, codes = np.unique(d[k].to_numpy(dtype=str), return_inverse=True)
        arrays[k+'_labels'] = categories
        arrays[k] = codes.astype('uint16')
    for k in ('input_rep','partition'):
        arrays[k] = d[k].to_numpy('uint8')
    for k in NUMERIC_FIELDS:
        arrays[k] = d[k].to_numpy('float64')
    with path.open("wb") as stream:
        np.savez_compressed(stream, **arrays)


def rebuild_shared_inputs(correspondence, destination):
    """Restore the exact sealed panel from the two canonical correspondence studies."""
    atr = correspondence / 'atr'
    spec = spec_from_file_location('atr_score_alignment', atr / 'analysis/score_alignment.py')
    scoring = module_from_spec(spec)
    spec.loader.exec_module(scoring)
    files = sorted((atr / 'engine/fits').glob('*/predictions.csv.gz'))
    design = scoring.read_design(files, atr / 'probe/results/moderator_oof.csv.gz')
    observations = scoring.score_observations(design, atr / 'evidence/all_targets_FOR_SCORING.csv')
    with TemporaryDirectory() as scratch:
        csv_path = Path(scratch) / 'all_oof.csv.gz'
        scoring.write_frame(observations, csv_path)
        rows = read_original(csv_path, correspondence / 'parpi/observed/results/pair_ledger.csv.gz')
    save_compact(rows, destination)
    pd.testing.assert_frame_equal(rows, read_compact(destination), check_dtype=False, check_exact=True)
    expected = '563d0ac5940f715d54287db76f66bd5e09375ab54e647eb061be7bad5a9dacb9'
    if sha256(destination.read_bytes()).hexdigest() != expected:
        raise ValueError('Rebuilt diagnostic NPZ differs from the paper reference')


def read_compact(path):
    with np.load(path, allow_pickle=False) as data:
        cols = {k:data[k] for k in NUMERIC_FIELDS+['input_rep','partition']}
        for k in ('study','pair_id'):
            cols[k] = data[k+'_labels'][data[k]]
        return pd.DataFrame(cols)[FIELDS]


def corr(x,y):
    return float(spearmanr(x,y).statistic)


def diagnose(d,out):
    expected = {'ATR':(2,15750),'PARPi 2022':(1,6486),'PARPi 2023':(1,6258)}
    if set(d.study)!=set(expected) or d.duplicated(FIELDS[:4]).any():
        raise ValueError("Study mismatch or repeated pair/replicate/partition key")
    if not np.isfinite(d[NUMERIC_FIELDS]).all().all():
        raise ValueError("Nonfinite prediction, outcome, or sensitivity")
    d = d.copy()
    d['delta'] = d.pred_sync-d.pred_ind
    d['absolute_movement'] = d.delta.abs()
    d['residual'] = d.observed-d.pred_ind
    d['gain'] = d.residual**2-(d.observed-d.pred_sync)**2
    d['residual_alignment'] = 2*d.residual*d.delta
    d['cost'] = d.delta**2
    d['identity_error'] = (d.gain-(d.residual_alignment-d.cost)).abs()
    if d.identity_error.max()>1e-12:
        raise ValueError("Residual decomposition failed")
    rows = []
    pair_tables = {}
    for (study,rep),cell in d.groupby(['study','input_rep']):
        partitions,pairs = expected[study]
        counts = cell.groupby('pair_id').size()
        if len(counts)!=pairs or not (counts==partitions).all():
            raise ValueError("Missing or duplicated partition in "+study)
        if not (cell.groupby('pair_id')['observed'].nunique()==1).all():
            raise ValueError("The same pair's target changed between partitions")
        # Average record-level magnitudes and gains; in ATR retain both fold partitions.
        bypair = cell.groupby('pair_id')[['rms','absolute_movement','gain','delta']].mean()
        pair_tables[study,rep] = bypair
        rows.append(dict(study=study,input_rep=rep,target_rep=3-int(rep),pairs=pairs,
                         held_out_rows=len(cell),rho_rms_abs_delta=corr(bypair.rms,bypair.absolute_movement),
                         rho_rms_gain=corr(bypair.rms,bypair.gain),mean_2r0delta=cell.residual_alignment.mean(),
                         mean_delta_squared=cell.cost.mean(),mean_gain=cell.gain.mean(),
                         max_abs_identity_error=cell.identity_error.max()))
    if len(rows)!=6:
        raise ValueError("Expected two directions per screen")
    pd.DataFrame(rows).to_csv(out/'within_screen.tsv',sep='\t',index=False,float_format='%.15g')
    keys = sorted(set.intersection(*(set(pair_tables[y,r].index) for y in ('PARPi 2022','PARPi 2023') for r in (1,2))))
    if len(keys)!=6257:
        raise ValueError("Unexpected number of shared PARPi pairs")
    crosses = []
    for repnames in ((1,), (2,), (1,2)):
        matched = {}
        for year in ('PARPi 2022','PARPi 2023'):
            slices = [pair_tables[year,rep].loc[keys,['delta','gain']] for rep in repnames]
            matched[year] = sum(slices[1:],slices[0])/len(slices)
        left,right = matched.values()
        crosses.append(dict(directions='+'.join(map(str,repnames)),pairs=len(keys),
                            rho_signed_delta=corr(left.delta,right.delta),
                            rho_observed_gain=corr(left.gain,right.gain)))
    result = pd.DataFrame(crosses)
    result.to_csv(out/'cross_year.tsv',sep='\t',index=False,float_format='%.15g')
    prior = pd.read_csv(HERE/'archived_rank_correlations.csv')
    for row, rep in zip(crosses,(1,2,0)):
        prev = prior[(prior.source_rep==rep)&(prior.target_rep==rep)&(~prior.rank_gene_effects_removed)].set_index('variable')
        np.testing.assert_allclose([row['rho_signed_delta'],row['rho_observed_gain']],prev.loc[['delta','gain'],'r'],atol=1e-13,rtol=0)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--from-correspondence', type=Path, help='Rebuild the compact NPZ from the correspondence study directory')
    cli.add_argument('--atr',type=Path,help='ATR primary all_oof.csv.gz')
    cli.add_argument('--parpi',type=Path,help='PARPi scored pair_ledger.csv.gz')
    cli.add_argument('--compact',type=Path,default=HERE/'sealed_inputs.npz')
    cli.add_argument('--out',type=Path,default=HERE)
    args = cli.parse_args()
    if bool(args.atr)!=bool(args.parpi):
        cli.error("Supply both source ledgers to rebuild the compact inputs")
    if args.from_correspondence and args.atr:
        cli.error('Choose --from-correspondence or supply two score ledgers')
    if args.from_correspondence:
        rebuild_shared_inputs(args.from_correspondence, args.compact)
    if args.atr:
        original = read_original(args.atr,args.parpi)
        save_compact(original,args.compact)
        # Verify exact numerical round-trip of every archived outcome and prediction.
        pd.testing.assert_frame_equal(original,read_compact(args.compact),check_dtype=False,check_exact=True)
    args.out.mkdir(parents=True,exist_ok=True)
    diagnose(read_compact(args.compact),args.out)


if __name__=='__main__':
    main()
