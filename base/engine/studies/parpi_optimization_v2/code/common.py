"""Common development-only data and trace utilities for adaptive PaD tuning."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import pandas as pd

WORK=Path(__file__).resolve().parents[1]
SOURCE=WORK.parent/'pad_external_v1_work'

def serial(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,Path):return str(x)
    raise TypeError(type(x).__name__)

def dump(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False,default=serial)+'\n')

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def load_development(year,rep,source=SOURCE):
    data=Path(source)/'parp_data'/str(year)/'data'
    rows=pd.read_csv(data/'eligible_features.csv').sort_values('row_id')
    rows=rows[rows.group.isin(['train','development'])].reset_index(drop=True)
    targets=pd.read_csv(data/'development_targets.csv')
    assert set(targets.group)<= {'train','development'}
    assert rows.row_id.is_unique and targets.row_id.is_unique
    joined=rows[['row_id','pair_id','hgnc_a','hgnc_b','group']].merge(targets,on=['row_id','pair_id','hgnc_a','hgnc_b','group'],how='left',validate='one_to_one')
    y=joined[f'rep{3-int(rep)}_target'].to_numpy(float)
    tr=np.flatnonzero(rows.group.eq('train'));va=np.flatnonzero(rows.group.eq('development'))
    assert len(tr)+len(va)==len(rows) and np.isfinite(y).all()
    key=f'{year}_D{rep}_Y{3-int(rep)}'
    k=json.loads((Path(source)/'results'/f'kernel_{key}'/'selected.json').read_text())
    e=json.loads((Path(source)/'results'/f'external_converged_{key}'/'selected.json').read_text())
    ext=e['winners'][e['best_external_model']]
    baseline={'K_PMF_b':float(ext['development_mse']),'ordinary_J':float(k['ordinary_joint']['dev_mse']),'PaD':float(k['PaD']['dev_mse'])}
    manifest={'source_files':{str(p):sha(p) for p in [data/'eligible_features.csv',data/'development_targets.csv',data/'gene_expression.npz',data/'gene_quality.csv']},
              'year':year,'input_rep':rep,'target_rep':3-int(rep),'n_train':len(tr),'n_development':len(va),
              'train_row_ids_sha256':hashlib.sha256(rows.iloc[tr].row_id.to_numpy('<i8').tobytes()).hexdigest(),
              'development_row_ids_sha256':hashlib.sha256(rows.iloc[va].row_id.to_numpy('<i8').tobytes()).hexdigest(),
              'baseline_development':baseline,'goal_mse':.95*baseline['K_PMF_b'],'old_test_targets_loaded':False}
    return data,rows,y,tr,va,baseline,manifest

def gene_design(rows,tr):
    gids=sorted(set(rows.iloc[tr].hgnc_a)|set(rows.iloc[tr].hgnc_b))
    mp={g:i for i,g in enumerate(gids)}
    assert (set(rows.hgnc_a)|set(rows.hgnc_b))<=set(gids)
    a=rows.hgnc_a.map(mp).to_numpy(int);b=rows.hgnc_b.map(mp).to_numpy(int)
    g=np.zeros((len(rows),len(gids)),float)
    g[np.arange(len(rows)),a]+=1;g[np.arange(len(rows)),b]+=1
    return g,a,b,np.asarray(gids)

def metrics(y,p):
    y=np.asarray(y);p=np.asarray(p)
    return {'mse':float(np.mean((y-p)**2)),'mae':float(np.mean(abs(y-p))),'r2':float(1-np.mean((y-p)**2)/np.var(y))}
