from pathlib import Path
import numpy as np
import pandas as pd
from sys import argv

root=Path(__file__).resolve().parent
pred=pd.read_csv(argv[1])
truth=pd.concat([pd.read_csv(root/'stage'/f'rho_warm_{year}.csv') for year in (2023,2022)]).rename(columns={'year':'batch'})
out=pred.merge(truth[['batch','pair_id','hgnc_a','hgnc_b','gene_a','gene_b','rho1','rho2','rep1_ut_ab','rep2_ut_ab','n_constructs','n_official_constructs']], on=['batch','pair_id','hgnc_a','hgnc_b','gene_a','gene_b'],how='left',validate='many_to_one',indicator=True)
assert out['_merge'].eq('both').all() and len(out)==2*(6258+6486)
for i in (1,2):
 x=out.loc[out.input_rep.eq(i)]
 np.testing.assert_allclose(x.ut_input,x[f'rep{i}_ut_ab'],atol=1e-9,rtol=1e-10)
out['observed_rho']=np.where(out.target_rep.eq(2),out.rho2,out.rho1)
out['inputrep_rho_qa_only']=np.where(out.input_rep.eq(2),out.rho2,out.rho1)
assert np.isfinite(out[['observed_rho','sr_rho_rankscore','kpmf_rho_rankscore']]).all().all()
out.drop(columns=['_merge']).to_csv(root/'pairs.csv.gz',index=False)
