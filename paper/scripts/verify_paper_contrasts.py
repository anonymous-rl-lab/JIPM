"""Verify paper contrasts against study records in the cleaned distribution."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from v52_sources import byte_source_paths

PAPER = Path(__file__).resolve().parents[1]
REPO = PAPER.parent

def main(out):
    # FULL and SHVB retain the same other phenotype columns.
    metrics = pd.read_csv(PAPER / 'data/theory_yeast/jonikas_static_metrics.csv').set_index('variant')
    summary = pd.read_csv(PAPER / 'data/theory_yeast/full_context_metadata.csv').iloc[0]
    full, no_metadata = metrics.loc['FULL'], metrics.loc['SHVB']
    delta = full.d_AUROC - no_metadata.d_AUROC
    assert round(delta, 6) == summary.directional_auc_change
    assert (no_metadata.known_correct, full.known_correct) == (summary.correct_before, summary.correct_after)
    assert full.n_known == no_metadata.n_known == summary.annotated_pairs == 21
    ledger = pd.read_csv(PAPER / 'data/applications/Fong_pair_ledger.csv.gz')
    midpoint = ledger.query("stratum=='switch' and factor=='midpoint_side'")
    effects_path = byte_source_paths()[Path('SourceData/Figures4-6/data/fong_changes.csv')]
    effects = pd.read_csv(effects_path).query("factor=='midpoint_side'").set_index('reference')
    count = int(midpoint.JIPM_strict_hit.sum())
    simple = int(count - effects.loc['tm_legacy_simple','net'])
    separate = int(count - effects.loc['end_all_best','net'])
    assert (len(midpoint), count, simple, separate) == (155, 76, 54, 76)
    # The two arms can agree on the wrong shortlist choice; an open action may change it.
    slots = pd.read_csv(REPO / 'studies/parpi_supplement/recent/full/expected/all_scored_slots.csv.xz')
    key = ['source_year', 'input_rep', 'anchor_id']
    we = slots.query("scope=='within' and method in ['functional','functional_disagree']").copy()
    r1, r2 = [we[f'selected_rank{i}'].eq(1) & we[f'selected_rho{i}'].lt(0) for i in (1,2)]
    we['first'] = np.where(we.input_rep.eq(1), r2, r1)
    changes = we.pivot(index=key, columns='method', values='first')
    opened, restricted = changes['functional'], changes['functional_disagree']
    assert len(changes)==1174 and changes.notna().all().all()
    gained, lost = int((opened & ~restricted).sum()), int((restricted & ~opened).sum())
    assert (gained, lost, int(opened.sum()), int(restricted.sum())) == (31,12,934,915)
    records = {
        'full_context_metadata': {'source_variants':['SHVB','FULL'], 'd_AUROC_gain':delta,
                                  'correct_before':20,'correct_after':21,'annotated_pairs':21},
        'Fong_midpoint':{'confirmed_switches':len(midpoint), 'JIPM':count,
                         'single_repeat_simple':simple,'separate_endpoint_control':separate},
        'PARPi_widening_reranking_permission':{'slots':len(changes), 'gains':gained, 'losses':lost,
                                                'net':gained-lost, 'diagnostic':True}
    }
    out.write_text(json.dumps(records, indent=2)+'\n')
    print('Verified full-context increment, measured switch stratum and paired changes after widening nomination permission.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    main(parser.parse_args().out)
