"""Profile the original rho fit without observing outer predictions until selection is complete."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
import torch

HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE/'protocol.json').read_text())


def init(source):
    global rho, panel
    torch.set_num_threads(1)
    module = importlib.util.spec_from_file_location('rho_native', source/'model/fit_curves.py')
    rho = importlib.util.module_from_spec(module)
    module.loader.exec_module(rho)
    panel = rho.Panel(source)


def profile(job):
    key = panel.choices[job]['group']
    obj = rho.TrainingObjective(rho.batch_for(panel, key, True))
    rows = []
    for i, factor in enumerate(SPEC['gamma_grid_in_units_log4']):
        gamma = np.log(4.)*factor
        cache = {}
        def evaluate(eta):
            eta = float(eta)
            if eta not in cache:
                with torch.no_grad():
                    l,p = obj.details(rho.tensor(eta), rho.tensor(gamma))
                cache[eta] = (float(l),float(p))
            return sum(cache[eta])
        grid = np.linspace(-np.log(16.),np.log(16.),SPEC['eta_initial_grid_points'])
        values = [evaluate(x) for x in grid]
        for j,val in enumerate(values):
            if (j and val > values[j-1]) or (j<len(grid)-1 and val > values[j+1]):
                continue
            minimize_scalar(evaluate, bounds=(grid[max(0,j-1)],grid[min(len(grid)-1,j+1)]),
                            method='bounded',options={'xatol':5.e-5})
        eta = min(cache,key=lambda x:(sum(cache[x]),abs(x),x))
        loss,penalty = cache[eta]
        rows.append(dict(pair_id=key,gamma_index=i,gamma=gamma,eta=eta,
                         inner_F_balanced_MSE=loss,curve_penalty=penalty,
                         inner_objective=loss+penalty,n_objective_evaluations=len(cache)))
    minimum=min(r['inner_objective'] for r in rows)
    for r in rows:
        delta=r['inner_objective']-minimum
        r['excess_objective']=delta
        r['excess_relative']=delta/minimum
        for name,tol in SPEC['relative_near_tolerances'].items():
            r['near_'+name]=r['excess_relative']<=tol
        for name,tol in SPEC['absolute_sensitivity_tolerances'].items():
            r['near_'+name]=delta<=tol
    return pd.DataFrame(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--out',type=Path,default=HERE/'results')
    parser.add_argument('--workers',type=int,default=3)
    p=parser.parse_args()
    p.out.mkdir(exist_ok=True,parents=True)
    source=p.source.resolve()
    jobs = len(json.loads((source/'base/results/jonikas/PaD_choices.json').read_text()))
    assert jobs==84
    # Keep partial files in a protocol-specific working directory.
    import tempfile
    with tempfile.TemporaryDirectory(prefix='rho_profile_',dir=p.out) as temp:
        with ProcessPoolExecutor(max_workers=p.workers, initializer=init,initargs=(source,)) as pool:
            running={pool.submit(profile,j):j for j in range(jobs)}
            for i,f in enumerate(as_completed(running)):
                table=f.result()
                table.to_csv(Path(temp)/f'{running[f]:02d}.csv',index=False,float_format='%.17g')
                if i%10==9 or i+1==jobs:
                    print(f'completed {i+1}/{jobs} inner folds',flush=True)
        selection=pd.concat([pd.read_csv(Path(temp)/f'{j:02d}.csv',float_precision='round_trip') for j in range(jobs)])
        output=p.out/'inner_profile_locked.csv'
        selection.to_csv(output,index=False,float_format='%.17g')
    (p.out/'inner_lock.json').write_text(json.dumps({'inner_profile_sha256':digest(output),
        'protocol_sha256':digest(HERE/'protocol.json'),'native_train_source_sha256':digest(source/'model/fit_curves.py'),
        'n_folds':jobs,'n_profile_points':len(selection)},indent=2)+'\n')


if __name__=='__main__':
    main()
