"""Split all 188 same-year opportunities by the two historical choices, after the target-blind gate is fixed."""
from pathlib import Path
import argparse
import pandas as pd

def main(root):
    df=pd.read_csv(root/'within_188_opportunities.csv.gz')
    df['reference_choices']=df.equal_partner_id.eq(df.base_partner_id).map({True:'E_equals_B',False:'E_differs_B'})
    df['opportunities_188']=1
    summary=df.groupby(['method', 'reference_choices'],as_index=False).agg(
        opportunities_188=('original_188','sum'),repairs_188=('repaired_188','sum'),
        opportunities_153=('original_153','sum'),repairs_153=('repaired_153','sum'))
    assert summary.groupby('method').opportunities_188.sum().eq(188).all()
    assert summary.groupby('method').opportunities_153.sum().eq(153).all()
    summary.to_csv(root/'within_disagreement_opportunities.csv',index=False)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result_directory',type=Path)
    main(parser.parse_args().result_directory)
