#!/usr/bin/env python3
"""Losslessly pack or restore the frozen PARPi prediction evidence.

This is serialization only: no fitting, model selection, quantization or row
selection is performed. Every restored CSV must match its original SHA-256.
Binary64 values use reversible XOR and byte-plane encoding; decimal exceptions
are retained verbatim. The original scorer then parses identical CSV bytes.
"""
from pathlib import Path
import argparse, csv, hashlib, io, json, lzma
import numpy as np

IDENTITY=['row_id','pair_id','hgnc_a','hgnc_b','group']
CONSTANT=['input_rep','target_rep','batch']

def sha_bytes(data):return hashlib.sha256(data).hexdigest()
def sha(path):return sha_bytes(Path(path).read_bytes())
def dump(path,value):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def shuffle(values):
    a=np.ascontiguousarray(values,dtype='<u8')
    return np.ascontiguousarray(a.view('u1').reshape(-1,8).T).tobytes()
def unshuffle(data,count):
    return np.ascontiguousarray(np.frombuffer(data,dtype='u1').reshape(8,count).T).view('<u8').reshape(count)

def pack(root,output):
    root=root.resolve();output.mkdir(parents=True,exist_ok=True)
    seal=json.loads((root/'predictions_frozen.json').read_text())
    if seal['status']!='frozen':raise ValueError('Predictions are not frozen')
    meta={'format':'PARPi exact CSV ledger v1','seal_sha256':sha(root/'predictions_frozen.json'),
          'files':{},'identities':{},'prediction_files':[],'target_files':{},'total_prediction_rows':0}
    genes=[];groups=[];streams=[];known={};offset=0
    for name,entry in seal['files'].items():
        path=root/name
        if path.suffix!='.csv':continue
        with path.open(newline='') as f:
            reader=csv.DictReader(f)
            if not {'row_id','model','prediction'}<=set(reader.fieldnames):continue
            rows=list(reader);fields=reader.fieldnames
        data=path.read_bytes();expected=entry if isinstance(entry,str) else entry['sha256']
        if sha_bytes(data)!=expected:raise ValueError('Prediction changed after freezing: '+name)
        meta['files'][name]={'sha256':expected,'bytes':len(data)}
        constants={k:rows[0][k] for k in CONSTANT}
        if not all(all(r[k]==v for k,v in constants.items()) for r in rows):raise ValueError('Mixed job')
        order=list(dict.fromkeys(r['model'] for r in rows));n=len(rows)//len(order)
        if n*len(order)!=len(rows):raise ValueError('Uneven model coverage')
        identities=[[r[k] for k in IDENTITY] for r in rows[:n]];year=constants['batch']
        if year not in meta['identities']:
            encoded=[]
            for rowid,pair,a,b,group in identities:
                if pair!=a+'|'+b:raise ValueError('Unexpected pair identifier')
                for gene in (a,b):
                    if gene not in genes:genes.append(gene)
                if group not in groups:groups.append(group)
                encoded.append([int(rowid),genes.index(a),genes.index(b),groups.index(group)])
            meta['identities'][year]=encoded
        else:
            decoded=[]
            for rowid,a,b,g in meta['identities'][year]:
                decoded.append([str(rowid),genes[a]+'|'+genes[b],genes[a],genes[b],groups[g]])
            if identities!=decoded:raise ValueError('Rows differ between directions')
        info={'path':name,'fields':fields,'constants':constants,'rows_per_model':n,'models':[],
              'newline':'\r\n' if b'\r\n' in data else '\n'}
        previous=np.zeros(n,dtype='<u8')
        for j,model in enumerate(order):
            block=rows[j*n:(j+1)*n]
            if any(r['model']!=model for r in block):raise ValueError('Prediction CSV is not model-major')
            if [[r[k] for k in IDENTITY] for r in block]!=identities:raise ValueError('Model row order differs')
            values=np.array([float(r['prediction']) for r in block],dtype='<f8')
            if not np.isfinite(values).all():raise ValueError('Nonfinite predictions')
            key=(year,sha_bytes(values.tobytes()))
            spec={'name':model,'numeric_sha256':key[1]}
            exceptions={str(i):r['prediction'] for i,r in enumerate(block) if repr(float(values[i]))!=r['prediction']}
            if exceptions:spec['decimal_exceptions']=exceptions
            if key in known:
                spec['alias']=known[key]
            else:
                spec.update(offset=offset,length=n*8,previous_model=info['models'][-1]['name'] if j else None)
                streams.append(shuffle(values.view('<u8')^previous));offset+=n*8
                known[key]=[len(meta['prediction_files']),j]
            previous=values.view('<u8');info['models'].append(spec)
        meta['prediction_files'].append(info);meta['total_prediction_rows']+=len(rows)
    if len(meta['prediction_files'])!=8:raise ValueError('Expected four kernel and four final external files')
    meta['genes']=genes;meta['groups']=groups
    payload=b''.join(streams);(output/'predictions.bin.xz').write_bytes(lzma.compress(payload,preset=9))
    # The two held-out target tables are small enough to retain verbatim.
    for year in ['2023','2022']:
        name=f'parp_data/{year}/scoring_targets/test_targets.csv';data=(root/name).read_bytes()
        meta['files'][name]={'sha256':sha_bytes(data),'bytes':len(data)}
        meta['target_files'][name]=data.decode('utf-8')
    (output/'metadata.json.xz').write_bytes(lzma.compress(json.dumps(meta,ensure_ascii=False,separators=(',',':')).encode(),preset=9))
    manifest={'format':meta['format'],'prediction_rows':meta['total_prediction_rows'],
              'prediction_files':len(meta['prediction_files']),'models_per_job':14,'jobs':4,
              'precision':'Exact original CSV bytes, binary64 values, all groups and directions; no rounding or dropped rows.',
              'files':{p.name:{'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(output.glob('*.xz'))}}
    dump(output/'manifest.json',manifest)
    return manifest

def restore(capsule,output):
    manifest=json.loads((capsule/'manifest.json').read_text())
    for name,spec in manifest['files'].items():
        path=capsule/name
        if path.stat().st_size!=spec['bytes'] or sha(path)!=spec['sha256']:raise ValueError('Compact file changed: '+name)
    meta=json.loads(lzma.decompress((capsule/'metadata.json.xz').read_bytes()))
    stream=lzma.decompress((capsule/'predictions.bin.xz').read_bytes());decoded=[];checks={}
    def write_checked(name,data):
        spec=meta['files'][name]
        if len(data)!=spec['bytes'] or sha_bytes(data)!=spec['sha256']:raise ValueError('Original-byte reconstruction failed: '+name)
        path=output/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data);checks[name]=spec
    for job in meta['prediction_files']:
        year=job['constants']['batch'];n=job['rows_per_model'];models=[];previous=np.zeros(n,dtype='<u8')
        records=[]
        for rowid,a,b,g in meta['identities'][year]:
            a=meta['genes'][a];b=meta['genes'][b]
            records.append(dict(zip(IDENTITY,[str(rowid),a+'|'+b,a,b,meta['groups'][g]])))
        out=io.StringIO(newline='');writer=csv.DictWriter(out,fieldnames=job['fields'],lineterminator=job['newline']);writer.writeheader()
        for spec in job['models']:
            if 'alias' in spec:
                fi,mi=spec['alias'];values=decoded[fi][mi] if fi<len(decoded) else models[mi]
            else:
                start=spec['offset'];delta=unshuffle(stream[start:start+spec['length']],n)
                values=(delta^previous).view('<f8')
            if sha_bytes(values.tobytes())!=spec['numeric_sha256']:raise ValueError('Binary64 mismatch')
            exceptions=spec.get('decimal_exceptions',{})
            for i,(row,value) in enumerate(zip(records,values)):
                writer.writerow({**row,**job['constants'],'model':spec['name'],
                                 'prediction':exceptions.get(str(i),repr(float(value)))})
            models.append(values);previous=values.view('<u8')
        write_checked(job['path'],out.getvalue().encode());decoded.append(models)
    for name,text in meta['target_files'].items():write_checked(name,text.encode())
    audit={'status':'PASS','mode':'lossless released-evidence restoration, not a new fit',
           'prediction_rows':meta['total_prediction_rows'],'original_seal_sha256':meta['seal_sha256'],'exact_files':checks}
    dump(output/'compact_restoration_audit.json',audit);return audit

def main():
    ap=argparse.ArgumentParser(description=__doc__);sub=ap.add_subparsers(dest='command',required=True)
    p=sub.add_parser('pack');p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p=sub.add_parser('restore');p.add_argument('--capsule',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();result=pack(a.root,a.output) if a.command=='pack' else restore(a.capsule,a.output)
    print(json.dumps({k:v for k,v in result.items() if k not in ['files','exact_files']},indent=2))

if __name__=='__main__':main()
