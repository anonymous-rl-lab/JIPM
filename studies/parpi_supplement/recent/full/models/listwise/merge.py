"""Verify both source-only receipts and merge nominations without loading outcomes."""
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run(folder, out):
    keys = ['scope','source_year','target_year','input_rep','anchor_id']
    inputs = {}
    papers = []
    for year in (2022,2023):
        receipt = folder/f'seal_{year}.json'
        audit = json.loads(receipt.read_text())
        ranks = folder/f'scores_{year}.csv.gz'
        top = folder/f'nominations_{year}.csv'
        assert audit['source']==year and audit['picks']==sha(top) and audit['ranks']==sha(ranks)
        d = pd.read_csv(ranks,float_precision='round_trip')
        p = pd.read_csv(top,float_precision='round_trip')
        pd.testing.assert_frame_equal(d[d.choice_order.eq(1)].reset_index(drop=True), p)
        assert d.train_year.eq(year).all() and not d.duplicated(keys+['partner_id']).any()
        assert ((d.scope=='cross') == (d.source_year==year)).all()
        assert d.target_year.ne(year).all()
        assert (d.full_rank.le(3)|d.single_rank.le(3)).all()
        inputs[receipt.name]=sha(receipt)
        papers.append(d)
    d = pd.concat(papers).sort_values(keys+['choice_order']).reset_index(drop=True)
    size=d.groupby(keys,sort=False).size()
    assert size.between(3,6).all()
    assert d.choice_order.eq(d.groupby(keys,sort=False).cumcount()+1).all()
    top=d[d.choice_order.eq(1)]
    assert top.scope.value_counts().to_dict()=={'within':1174,'cross':582}
    out.mkdir(parents=True, exist_ok=True)
    files=[out/'candidate_scores.csv.gz',out/'nominations.csv']
    d.to_csv(files[0], index=False, float_format='%.17g', compression={'method':'gzip','mtime':0})
    top.to_csv(files[1], index=False, float_format='%.17g')
    stamp=dict(worker_receipts=inputs, files={f.name:sha(f) for f in files}, candidate_rows=len(d), nomination_rows=len(top))
    (out/'seal.json').write_text(json.dumps(stamp,indent=2)+'\n')
    print(json.dumps(stamp))


if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('--inputs',required=True,type=Path)
    arg.add_argument('--out',required=True,type=Path)
    a=arg.parse_args()
    run(a.inputs,a.out)
