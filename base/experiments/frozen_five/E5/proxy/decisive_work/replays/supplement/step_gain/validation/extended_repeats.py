"""Apply the pre-existing Hsp12 proximity readout to the full raw EV3 series, without outcomes."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib,subprocess,tempfile,io,json,sys,warnings
import pandas as pd
import numpy as np

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OUT=HERE/'results';ORIG=ROOT/'pad_expression_direction/repeats'
P=['a','b']; tasks=['rate','duration']
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def material():
    old=pd.read_csv(ORIG/'data/queries144.csv',float_precision='round_trip')
    q=pd.read_csv(HERE/'input/queries.csv')[['a','b','a_name','b_name']].rename(columns={'a_name':'a_symbol','b_name':'b_symbol'})
    allq=pd.concat([old[P+['a_symbol','b_symbol']].assign(cohort='historical'),q.assign(cohort='extension')],ignore_index=True)
    assert len(allq)==541 and not allq.duplicated(P).any()
    # Match exactly the archived fit_historical.clock_map with the focal symbols dropped.
    sys.path.insert(0,str(ROOT/'pad_amount_time/model'))
    from fit_historical import clock_map
    singles=pd.read_csv(ROOT/'pad_amount_time/model/data/single_inputs.csv').set_index('symbol')
    rows=[]
    for r in allq.itertuples():
        rec=dict(a=r.a,b=r.b)
        for t in tasks:
            anchors=singles[t+'_anchor'].drop(index=[r.a_symbol,r.b_symbol],errors='ignore').dropna()
            mapping,_,_=clock_map(anchors,singles[t+'_color'])
            rec[t+'_A']=mapping.get(r.a_symbol,np.nan);rec[t+'_B']=mapping.get(r.b_symbol,np.nan);rec[t+'_anchors']=len(anchors)
        rows.append(rec)
    refs=pd.DataFrame(rows)
    c=old.merge(refs,on=P,suffixes=('_old','_new'))
    cols=['rate_A','rate_B','duration_A','duration_B']
    max_err=np.abs(c[[k+'_new' for k in cols]].values-c[[k+'_old' for k in cols]].values).max()
    assert max_err<1e-10
    allq=allq.merge(refs,on=P,validate='one_to_one')
    assert np.isfinite(allq[cols]).all().all()
    return allq,max_err
def source(q):
    ev3=ORIG/'data/EV3.xlsx';meta=json.loads((ORIG/'data/provenance.json').read_text())
    assert digest(ev3)==meta['EV3_sha256']
    nm={tuple(sorted([r.a_symbol,r.b_symbol])):(r.a,r.b) for r in q.itertuples()}
    rec=[]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',UserWarning);sheet=pd.read_excel(ev3,sheet_name='Data')
    for no,row in enumerate(sheet.itertuples(index=False,name=None),2):
        pair=nm.get(tuple(sorted(str(x).upper() for x in row[:2])))
        if pair is None:continue
        for rep in range(1,4):
            y=np.asarray(row[2+6*(rep-1):2+6*rep],float)
            valid=np.all(np.isfinite(y)&(y>0));rec.append((*pair,no,rep,valid,y.max()-y[0] if valid else np.nan,*y))
    return pd.DataFrame(rec,columns=P+['layout','rep','complete','net_gfp']+[f'y{i*18}' for i in range(6)])
def refit(curves):
    valid=curves[curves.complete]
    fcols=['layout','rep']+[f'y{i*18}' for i in range(6)]
    with tempfile.TemporaryDirectory() as tmp:
        exe=Path(tmp)/'fit'
        subprocess.run(['g++','-O3','-std=c++17',str(ORIG/'fit.cpp'),'-o',str(exe)],check=True)
        def job(arg):
            grid,idx=arg
            inp=valid.iloc[idx][fcols].to_csv(header=False,index=False,sep=' ')
            z=subprocess.run([str(exe),str(grid)],input=inp,text=True,check=True,capture_output=True)
            return pd.read_csv(io.StringIO(z.stdout),sep=' ',names=['layout','rep','on','off','fit_rate','base','loss']).assign(grid=grid)
        with ThreadPoolExecutor(max_workers=6) as pool:
            jobs=[(g,i) for i in np.array_split(np.arange(len(valid)),12) for g in (2,3)]
            allfits=pd.concat(pool.map(job,jobs),ignore_index=True)
    assert len(allfits)==2*len(valid)
    chosen=allfits.sort_values(['loss','grid']).drop_duplicates(['layout','rep'])
    return curves.merge(chosen,on=['layout','rep'],how='left',validate='one_to_one')
def build():
    q,coorderr=material();z=refit(source(q))
    diff=z.off-z.on;z['duration']=diff.where(diff.gt(0));z['rate']=z.net_gfp/z.duration
    reps=z.groupby(P+['rep'],as_index=False).agg(duration=('duration','median'),rate=('rate','median'),valid_layouts=('duration','count'))
    rows=[];supported=[]
    for t in tasks:
        r=reps.merge(q,on=P,validate='many_to_one')
        val=r[t];d=abs(val-r[t+'_B'])-abs(val-r[t+'_A'])
        valid=np.isfinite(val)
        r['sgn']=np.where(valid&d.gt(1e-9),1,np.where(valid&d.lt(-1e-9),-1,0))
        r['tie']=valid&d.abs().le(1e-9);r['task']=t;r['rep_value']=r[t];r['single_A']=r[t+'_A'];r['single_B']=r[t+'_B']
        rows.append(r[P+['cohort','task','rep','valid_layouts','rep_value','single_A','single_B','sgn','tie']])
        for (a,b,cohort),g in r.groupby(P+['cohort']):
            na=int(g.sgn.eq(1).sum()); nb=int(g.sgn.eq(-1).sum()); tie=int(g.tie.sum())
            n=na+nb+tie; good=n>=2 and max(na,nb)==n
            supported.append(dict(a=a,b=b,cohort=cohort,task=t,n_repeats=n,n_A=na,n_B=nb,n_tie=tie,clear=good,near_sign=(1 if na>nb else -1) if good else 0))
    rep=pd.concat(rows);supp=pd.DataFrame(supported)
    hist=pd.read_csv(ORIG/'results/readout_support.csv')
    merge=supp.query('cohort=="historical"').merge(hist,on=P+['task'],suffixes=('_new','_old'),validate='one_to_one')
    for col in ['n_repeats','n_A','n_B','n_tie','clear','near_sign']:
        assert (merge[col+'_new']==merge[col+'_old']).all()
    archive=pd.read_csv(ORIG/'data/archived_fits.csv'); aa=z.merge(archive,on=['layout','rep'],suffixes=('_new','_old'),validate='one_to_one')
    assert len(aa)==438 and aa.complete.sum()==349
    for col in ['on','off']:np.testing.assert_allclose(aa.loc[aa.complete,col+'_new'],aa.loc[aa.complete,col+'_old'],rtol=2e-9,atol=1e-9)
    extkeys=q.query('cohort=="extension"')[P]
    z.merge(extkeys,on=P).to_csv(OUT/'extended_repeat_fits.csv.gz',index=False,float_format='%.15g',compression={'method':'gzip','mtime':0})
    rep.query('cohort=="extension"').to_csv(OUT/'extended_repeat_trajectories.csv.gz',index=False,float_format='%.15g',compression={'method':'gzip','mtime':0})
    ep=supp.query('cohort=="extension"').drop(columns='cohort').sort_values(P+['task'])
    ep.to_csv(OUT/'extended_repeat_support.csv',index=False)
    receipt=dict(data_rows=len(z),historical_source_curves=438,external_source_curves=len(z)-438,raw_sha256=digest(ORIG/'data/EV3.xlsx'),fit_cpp_sha256=digest(ORIG/'fit.cpp'),max_old_single_ref_error=coorderr,verified_historical_endpoint_rows=len(merge),verified_historical_complete_fits=int(aa.complete.sum()),historical_both_clear=int(supp.query('cohort=="historical"').pivot(index=P,columns='task',values='clear').all(axis=1).sum()),external_digest=digest(OUT/'extended_repeat_support.csv'))
    (OUT/'extended_repeat_proxy_lock.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(receipt,flush=True)
if __name__=='__main__':build()
