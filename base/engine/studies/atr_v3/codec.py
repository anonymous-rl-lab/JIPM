"""Restore original training inputs and the observed reference scores used by the current paper."""
from pathlib import Path
import csv, hashlib, io, itertools, json, lzma, shutil
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent

def sha_bytes(value):return hashlib.sha256(value).hexdigest()
def sha(path):return sha_bytes(Path(path).read_bytes())
def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def csv_bytes(rows,fields,encoding='utf-8',newline='\n'):
    s=io.StringIO(newline='');w=csv.DictWriter(s,fieldnames=fields,lineterminator=newline)
    w.writeheader();w.writerows([{k:r[k] for k in fields} for r in rows]);return s.getvalue().encode(encoding)
def unshuffle(data,count):
    a=np.frombuffer(data,dtype='u1').reshape(8,count)
    return np.ascontiguousarray(a.T).view('<u8').reshape(count)

class Ledger:
    def __init__(self,root=HERE):
        self.root=Path(root);self.manifest=json.loads((self.root/'manifest.json').read_text())
        for name,entry in self.manifest['files'].items():
            path=self.root/name
            if path.stat().st_size!=entry['bytes'] or sha(path)!=entry['sha256']:
                raise ValueError('Compact evidence hash mismatch: '+name)
        self.meta=json.loads(lzma.decompress((self.root/'data/metadata.json.xz').read_bytes()))
        self.models=self.meta['models'];self.checked=[];self._splits=None
        self.genes=dict(self.meta['genes']);self.pairs=list(itertools.combinations(self.genes,2))
        self.initial_rows=[]
        for (a,b),code in zip(self.pairs,self.meta['initial_group_codes']):
            self.initial_rows.append(dict(hgnc_a=a,hgnc_b=b,gene_a=self.genes[a],gene_b=self.genes[b],group=self.meta['groups'][int(code)]))
        self.rows=[]
        for i,(p,n) in enumerate(zip(self.meta['eligible_pair_indices'],self.meta['n_constructs'])):
            r=self.initial_rows[p].copy();r={'row_id':i,'pair_id':r['hgnc_a']+'|'+r['hgnc_b'],**r,'n_constructs':n};self.rows.append(r)
        stream=lzma.decompress((self.root/'data/targets.xz').read_bytes());n=len(self.rows);offset=n*2*8
        target=unshuffle(stream[:offset],n*2).reshape(2,n).T.copy();self.target_arrays={}
        for name,spec in self.meta['target_files'].items():
            ids=np.array(spec['row_ids'],dtype=int);values=target[ids].copy()
            if name!='all_targets_FOR_SCORING.csv':
                length=len(ids)*2*8;delta=unshuffle(stream[offset:offset+length],len(ids)*2).reshape(2,len(ids)).T
                values^=delta;offset+=length
            self.target_arrays[name]=values.view('<f8')
        if offset!=len(stream):raise ValueError('Unexpected target payload length')

    def check(self,path,value):
        ref=self.meta['files'][path]
        if len(value)!=ref['bytes'] or sha_bytes(value)!=ref['sha256']:
            raise ValueError('Original-byte reconstruction differs: '+path)
        if path not in self.checked:self.checked.append(path)
        return value

    def targets_csv(self,name='all_targets_FOR_SCORING.csv'):
        spec=self.meta['target_files'][name];rows=[]
        for i,vals in zip(spec['row_ids'],self.target_arrays[name]):
            r=self.rows[i].copy();r.update(rep1_target=repr(float(vals[0])),rep2_target=repr(float(vals[1])));rows.append(r)
        return self.check('data/'+name,csv_bytes(rows,spec['fields'],newline=spec['newline']))

    def splits(self):
        if self._splits is not None:return self._splits
        from sklearn.model_selection import KFold
        groups=np.array([r['group'] for r in self.rows]);universe=np.flatnonzero(np.isin(groups,['train','development','primary_pair_test']))
        specs={}
        for repeat,seed in enumerate([20261128,20261129]):
            for fold,(tr,te) in enumerate(KFold(n_splits=5,shuffle=True,random_state=seed).split(universe)):
                name=f'r{repeat}_f{fold}';core=self.meta['split_cores'][name];train=np.sort(universe[tr]);test=np.sort(universe[te])
                perm=np.random.default_rng(core['inner_split_seed']).permutation(train);ndev=int(round(.2*len(train)))
                spec={k:core[k] for k in ['name','repeat','fold','kind']}
                spec.update(universe=universe.tolist(),inner_train=np.sort(perm[ndev:]).tolist(),inner_dev=np.sort(perm[:ndev]).tolist(),outer_train=train.tolist(),outer_test=test.tolist())
                spec.update({k:v for k,v in core.items() if k not in spec});specs[name]=spec
        core=self.meta['split_cores']['historical_split'];spec={k:core[k] for k in ['name','repeat','fold','kind']}
        spec.update(universe=list(range(len(self.rows))),inner_train=np.flatnonzero(groups=='train').tolist(),inner_dev=np.flatnonzero(groups=='development').tolist(),
                    outer_train=np.flatnonzero(np.isin(groups,['train','development'])).tolist(),outer_test=np.flatnonzero(~np.isin(groups,['train','development'])).tolist())
        spec.update({k:v for k,v in core.items() if k not in spec});specs['historical_split']=spec
        for name,spec in specs.items():
            b=(json.dumps(spec,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode();self.check('protocol/splits/'+name+'.json',b)
            assert set(spec['inner_train']).isdisjoint(spec['inner_dev'])
            assert set(spec['inner_train'])|set(spec['inner_dev'])==set(spec['outer_train'])
            assert set(spec['outer_train']).isdisjoint(spec['outer_test'])
            assert set(spec['outer_train'])|set(spec['outer_test'])==set(spec['universe'])
        self._splits=specs;return specs

    def training_label_csv(self,name):
        rows=list(csv.DictReader(io.StringIO(self.targets_csv().decode())))
        ids=set(self.splits()[name]['outer_train']);fields=['row_id','hgnc_a','hgnc_b','rep1_target','rep2_target']
        b=csv_bytes([r for r in rows if int(r['row_id']) in ids],fields)
        return self.check('protocol/training_labels/'+name+'.csv',b)

    def iter_predictions(self,export=None):
        """Reconstruct the three published, parsed CV model columns used by current comparisons."""
        directory = self.root / 'data/cv_selected'
        records = json.loads((directory/'metadata.json').read_text())
        values = lzma.decompress((directory/'values.xz').read_bytes())
        splits = self.splits()
        offset = 0
        for job in self.meta['jobs']:
            if job['kind'] != 'repeated_cv':
                continue
            record = records[job['name']]
            ids = splits[job['split']]['outer_test']
            models = record['models']
            size = len(models)*8*len(ids)
            encoded = np.frombuffer(values[offset:offset+size],dtype='u1')
            bits = encoded.reshape(8,-1).T.copy().view('<u8').reshape(len(models),-1)
            np.bitwise_xor.accumulate(bits,axis=0,out=bits)
            offset += size
            buf = io.StringIO(newline='')
            writer = csv.writer(buf,lineterminator='\n')
            writer.writerow(job['csv_fields'])
            fixed = {key:job[key] for key in ('split','repeat','fold','kind','input_rep','target_rep')}
            for model,predictions in zip(models,bits.view('<f8')):
                for idx,score in zip(ids,predictions):
                    row = {**self.rows[idx],**fixed,'model':model,'prediction':format(score,'.17g')}
                    writer.writerow([row[k] for k in job['csv_fields']])
            raw = buf.getvalue().encode()
            if sha_bytes(raw) != record['sha256']:
                raise ValueError('ATR reference table differs: '+job['name'])
            if export is not None:
                out = Path(export)/job['name']/'outer_predictions.csv'
                out.parent.mkdir(parents=True,exist_ok=True)
                out.write_bytes(raw)
            yield job,pd.read_csv(io.BytesIO(raw),float_precision='round_trip')
        if offset!=len(values):
            raise ValueError('Unexpected retained ATR payload length')

    def selected_configs(self):
        rows=[]
        for job in self.meta['jobs']:
            configs=json.loads(self.meta['texts']['results/'+job['name']+'/selected_configs.json'])
            assert set(configs)==set(self.models)
            for model,cfg in configs.items():
                rows.append({'job':job['name'],**{k:job[k] for k in ['split','kind','repeat','fold','input_rep','target_rep']},
                             'direction':f"D{job['input_rep']}_Y{job['target_rep']}",'model':model,**cfg})
        return pd.DataFrame(rows)

    def restore_small_inputs(self,output):
        out=Path(output);out.mkdir(parents=True,exist_ok=True)
        for name,text in self.meta['texts'].items():
            if name.startswith('protocol/') or name.startswith('data/'):
                path=out/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(self.check(name,text.encode()))
        name='data/source_metadata/protocol/ATR_initial_pair_split.csv'
        b=csv_bytes(self.initial_rows,['hgnc_a','hgnc_b','gene_a','gene_b','group'],'utf-8-sig','\r\n')
        (out/name).write_bytes(self.check(name,b))
        proj=self.meta['rna_obs_projection']
        source_path=out/'data/source_metadata/source_manifest.json';source_manifest=json.loads(source_path.read_text())
        shutil.copyfile(source_path,source_path.with_name('source_manifest_original.json'))
        entry=source_manifest['source_metadata_files'][str(Path(proj['path']).relative_to('data/source_metadata'))]
        entry.update(sha256=proj['sha256'],bytes=proj['bytes'],original_sha256=self.meta['files'][proj['path']]['sha256'],projection_columns=proj['columns'],projection_reason=proj['reason'],projection_derivation=proj['derivation'])
        dump(source_path,source_manifest)
        for name in self.meta['target_files']:(out/'data'/name).write_bytes(self.targets_csv(name))
        for name,spec in self.splits().items():
            dump(out/'protocol/splits'/f'{name}.json',spec)
            path=out/'protocol/training_labels'/f'{name}.csv';path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(self.training_label_csv(name))
        for name,entry in self.meta['files'].items():
            if name.startswith('code/'):
                source=self.root/'original_code'/name.removeprefix('code/')
                if source.stat().st_size!=entry['bytes'] or sha(source)!=entry['sha256']:
                    raise ValueError('Original fitting/extraction source changed: '+name)
        shutil.copytree(self.root/'original_code',out/'code',dirs_exist_ok=True)
        shutil.copyfile(self.root/'requirements.txt',out/'requirements.txt')
        return out

    def references(self,output):
        out=Path(output);out.mkdir(parents=True,exist_ok=True)
        for name,text in self.meta['texts'].items():
            if name.startswith('scoring/'):
                path=out/Path(name).name;path.write_bytes(self.check(name,text.encode()))

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--predictions',action='store_true');args=ap.parse_args()
    ledger=Ledger();ledger.restore_small_inputs(args.output)
    if args.predictions:
        for job,pred in ledger.iter_predictions(args.output/'decoded_predictions'):print(job['name'],len(pred),flush=True)
    print(json.dumps({'source_files_restored_and_checked':len(ledger.checked),'fitted_models_included':False}))
