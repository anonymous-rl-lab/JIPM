"""Reconstruct original order and reverse-order margins from forward scores."""
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path, **kwargs):
    return pd.read_csv(path, float_precision="round_trip", **kwargs)


def exchange_readout(direct, swapped):
    return (direct + swapped) / 2, (direct - swapped) / 2


def jonikas(engine, ref_path, dest):
    ref = read_csv(ref_path)
    layout = read_csv(engine / "data/prepared/KEGG.csv")
    choices = json.loads((ref_path.parent / "PaD_choices.json").read_text())
    assert len(ref) == 168 and ref.pair.nunique() == len(choices) == 84
    assert ref[['a','b','pair']].equals(layout[['a','b','pair']])
    cols = pd.MultiIndex.from_frame(ref[['a','b']])
    reversed_cols = pd.MultiIndex.from_arrays([ref.b, ref.a], names=['a','b'])
    twin_index = cols.get_indexer(reversed_cols)
    assert min(twin_index) >= 0 and np.array_equal(twin_index[twin_index], np.arange(len(ref)))
    direct = ref.score.to_numpy()
    # Read only one original scoring column; recover the reverse by finding the
    # other observed order and checking that it belongs to the same held-out fit.
    swapped = direct[twin_index]
    covered = np.zeros(len(ref), int)
    for fold in choices:
        held = np.asarray(fold['test_indices'])
        assert len(held) == 2 and set(held) == set(twin_index[held])
        assert ref.pair.iloc[held].eq(fold['group']).all()
        covered[held] += 1
    assert np.all(covered == 1)
    support, direction = exchange_readout(direct, swapped)
    swapped_support, swapped_direction = exchange_readout(swapped, direct)
    assert np.array_equal(support, swapped_support) and np.array_equal(direction, -swapped_direction)
    diffs = {k:float(np.max(np.abs(ref[k]-x))) for k,x in [('reverse_score',swapped),('direction',direction),('support',support)]}
    assert max(diffs.values()) < 1e-11
    assert np.array_equal(np.sign(ref.direction), np.sign(direction))
    known = ref.target.eq(1)
    assert int(known.sum())==21 and int(np.sum(direction[known]>0))==20
    check = pd.DataFrame({'a':ref.a,'b':ref.b,'pair':ref.pair,'twin_row':twin_index,'target_annotation':ref.target,
                          'score':direct,'paired_order_score':swapped,'direction':direction,'support':support})
    check.to_csv(dest/'jonikas_exchange.csv', index=False)
    return {'scope':'Existing native fitted scores; this check reconstructs the swapped order by row identity, independently of stored reverse_score/direction/support.',
            'score_source_sha256':sha(ref_path),'ordered_rows':len(ref),'endpoint_folds':len(choices),
            'max_abs_difference':diffs,'changed_signs_or_ties':0,'annotated_correct':int(np.sum(direction[known]>0)),
            'n_annotated':int(known.sum()),'full_auroc':float(roc_auc_score(ref.target,direct)),
            'direction_auroc':float(roc_auc_score(ref.target,direction))}


