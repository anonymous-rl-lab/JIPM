"""List each scored nomination file and method; allow repeated input basenames."""
import argparse
import hashlib
import pandas as pd
from pathlib import Path

def main(paths,out):
    rows=[]
    for path in paths:
        table=pd.read_csv(path,usecols=['method','scope'])
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        methods=sorted(table.method.unique())
        for name in methods:
            d=table.loc[table.method==name]
            rows.append(dict(method=name,filename=path.name,sha256=digest,methods_in_file=len(methods),
                             cross_slots=int(d.scope.eq('cross').sum()),within_slots=int(d.scope.eq('within').sum())))
    frame=pd.DataFrame(rows).sort_values('method')
    assert frame.method.is_unique
    frame.to_csv(out,index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--methods',type=Path,nargs='+',required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    main(args.methods,args.out)
