#!/usr/bin/env python3
"""Recreate the unused author-style guide-position T0 diagnostic, without targets."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--qc-dir',type=Path,required=True)
    args=p.parse_args();directory=args.qc_dir.resolve()
    z=np.load(directory/'t0_counts.npz',allow_pickle=False);x=z['t0_rep1'];y=z['t0_rep2']
    assert (x>=0).all() and (y>=0).all()
    frame=pd.DataFrame({'guide_id':z['guide_ids'],
        'first_position_T0_R1_median':np.median(x,axis=1),'first_position_T0_R2_median':np.median(y,axis=1),
        'second_position_T0_R1_median':np.median(x,axis=0),'second_position_T0_R2_median':np.median(y,axis=0)})
    frame['would_fail_author_first_position_35']=(frame.first_position_T0_R1_median<=35)|(frame.first_position_T0_R2_median<=35)
    frame['would_fail_author_second_position_35']=(frame.second_position_T0_R1_median<=35)|(frame.second_position_T0_R2_median<=35)
    frame.to_csv(directory/'author_guide_position_median35_DESCRIPTIVE_ONLY.csv',index=False)
    result={'scope':'T0-only description; not applied to the sealed cohort or any endpoint',
            'guide_positions':2*len(frame),'first_position_would_fail':int(frame.would_fail_author_first_position_35.sum()),
            'second_position_would_fail':int(frame.would_fail_author_second_position_35.sum()),'endpoint_numeric_values_read':0}
    (directory/'author_guide_position_median35_DESCRIPTIVE_ONLY.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
