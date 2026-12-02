#!/usr/bin/env python3
"""Lossless, hash-checked column codec for the published PaD CSV evidence.

No prediction is rounded or dropped. Float64 payloads retain all bits; original
decimal spellings that differ from Python's shortest round-trip form are saved
verbatim as exceptions. Mean predictions may use an explicit seed mean
as a predictor, but every differing bit is stored as an XOR correction.

encode --manifest PATH --work-root PATH --old-root PATH --output FILE.padc
decode --capsule FILE.padc --output ENGINE_DIR
verify --capsule FILE.padc

decode strips the original leading PaD/ path component. Its remaining paths
are restored beneath ENGINE_DIR, without overwriting divergent existing files.
Only the standard library and NumPy are needed.
"""
from pathlib import Path, PurePosixPath
import argparse,hashlib,json,lzma,os,secrets,stat,sys,time,zipfile
import numpy as np

FORMAT='pad-exact-csv-columns-v1'
def digest(b):return hashlib.sha256(b).hexdigest()
def require(condition,message):
    if not condition:raise ValueError(message)
def dump(path,obj):Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
def planes(a):return np.ascontiguousarray(a).view('u1').reshape(-1,a.dtype.itemsize).T.copy().tobytes()
def unplanes(data,dtype):
    dt=np.dtype(dtype)
    return np.frombuffer(data,dtype='u1').reshape(dt.itemsize,-1).T.copy().view(dt).reshape(-1)
def path_for(row,work,old):return (work if row['scope']=='work' else old)/row['source']
def mean_predictor(values,n):
    mat=values.reshape(-1,n)
    out=np.zeros(n,dtype='<f8')
    for row in mat:np.add(out,row,out=out)
    np.divide(out,len(mat),out=out)
    return out

def safe_member_parts(member):
    require(isinstance(member,str) and '\\' not in member and '\0' not in member,'Unsafe restore member')
    parts=member.split('/')
    require(len(parts)>=2 and parts[0]=='PaD' and all(p not in ('','.','..') for p in parts),'Unsafe restore member: '+member)
    return parts[1:]

def safe_parent_fd(output,parts):
    """Open every ancestor without following links; keep the parent anchored.

    Descriptor-relative operations avoid checking a path and subsequently
    reopening it through a replaceable symbolic link. Fail closed where the
    required APIs are unavailable instead of silently weakening the contract.
    """
    required=(os.open,os.mkdir,os.link,os.unlink)
    require(os.name=='posix' and hasattr(os,'O_NOFOLLOW') and hasattr(os,'O_DIRECTORY')
            and all(f in os.supports_dir_fd for f in required),
            'Safe decode requires POSIX directory-descriptor APIs; use Linux/WSL. The verify command is still available on this platform.')
    root=Path(os.path.abspath(output))
    target=root.joinpath(*parts)
    require(os.path.commonpath((str(root),str(target)))==str(root),'Restore target escapes output root')
    flags=os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW
    fd=os.open(root.anchor,flags)
    try:
        for part in list(root.parts[1:])+parts[:-1]:
            try:os.mkdir(part,mode=0o755,dir_fd=fd)
            except FileExistsError:pass
            next_fd=os.open(part,flags,dir_fd=fd)
            os.close(fd);fd=next_fd
        return fd,target
    except BaseException:
        os.close(fd)
        raise

def verify_existing_at(parent_fd,name,target,size,sha256):
    try:fd=os.open(name,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK,dir_fd=parent_fd)
    except FileNotFoundError:return False
    with os.fdopen(fd,'rb') as source:
        info=os.fstat(source.fileno())
        require(stat.S_ISREG(info.st_mode),'Refusing nonregular existing file: '+str(target))
        require(info.st_size==size,'Refusing divergent existing file: '+str(target))
        h=hashlib.sha256()
        for chunk in iter(lambda:source.read(1024*1024),b''):h.update(chunk)
        require(h.hexdigest()==sha256,'Refusing divergent existing file: '+str(target))
    return True

def safe_restore_file(output,member,data,sha256):
    parts=safe_member_parts(member);parent_fd,target=safe_parent_fd(output,parts)
    name=parts[-1];temporary=None
    try:
        if verify_existing_at(parent_fd,name,target,len(data),sha256):return 'verified_existing'
        for _ in range(100):
            candidate='.'+name+'.'+secrets.token_hex(16)+'.tmp-padc'
            try:fd=os.open(candidate,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600,dir_fd=parent_fd)
            except FileExistsError:continue
            temporary=candidate;break
        else:raise RuntimeError('Could not allocate an exclusive temporary file')
        with os.fdopen(fd,'wb') as out:
            out.write(data);out.flush();os.fsync(out.fileno())
        try:
            # link() is atomic and refuses any destination already in place.
            # replace()/POSIX rename() would overwrite a concurrently created
            # file, so they must not be used for evidence restoration.
            os.link(temporary,name,src_dir_fd=parent_fd,dst_dir_fd=parent_fd,follow_symlinks=False)
        except FileExistsError:
            require(verify_existing_at(parent_fd,name,target,len(data),sha256),'Target changed during restore: '+str(target))
            return 'verified_existing'
        return 'restored'
    finally:
        if temporary is not None:
            try:os.unlink(temporary,dir_fd=parent_fd)
            except FileNotFoundError:pass
        os.close(parent_fd)

class Encoder:
    def __init__(self,z):self.z=z;self.blobs={};self.references={};self.stats={'float_tokens':0,'float_text_exceptions':0,'mean_predictor_files':0,'mean_differing_words':0}
    def blob(self,raw):
        h=digest(raw)
        if h not in self.blobs:
            comp=lzma.compress(raw,preset=6)
            self.z.writestr('blobs/'+h+'.xz',comp)
            self.blobs[h]={'raw_bytes':len(raw),'compressed_bytes':len(comp),'sha256':h}
        return h
    def token_column(self,tokens,stride):
        n=len(tokens)
        if all(x==tokens[0] for x in tokens):return {'kind':'constant','token':tokens[0].decode('utf-8')}
        period=n
        if stride and n%stride==0 and all(tokens[i:i+stride]==tokens[:stride] for i in range(stride,n,stride)):period=stride
        vals=tokens[:period]
        unique={};codes=[]
        for v in vals:
            if v not in unique:unique[v]=len(unique)
            codes.append(unique[v])
        dtype='<u1' if len(unique)<=256 else '<u2' if len(unique)<=65536 else '<u4'
        return {'kind':'dictionary','dictionary':self.blob(b'\n'.join(unique)),'codes':self.blob(planes(np.asarray(codes,dtype=dtype))),'dtype':dtype,'period':period,'repeat':n//period}
    def float_column(self,tokens,mean_ref=None):
        values=np.fromiter((float(x) for x in tokens),dtype='<f8',count=len(tokens))
        exceptions={str(i):x.decode('ascii') for i,x in enumerate(tokens) if str(float(values[i])).encode('ascii')!=x}
        self.stats['float_tokens']+=len(tokens);self.stats['float_text_exceptions']+=len(exceptions)
        words=values.view('<u8').copy();result={'kind':'float64','n':len(tokens)}
        if mean_ref:
            reference=self.references[mean_ref]['values'];n=len(values)
            expected=mean_predictor(reference,n)
            words^=expected.view('<u8')
            result['mean_reference']=mean_ref
            self.stats['mean_predictor_files']+=1;self.stats['mean_differing_words']+=int(np.count_nonzero(words))
        result['payload']=self.blob(planes(words))
        if exceptions:result['exceptions']=self.blob(json.dumps(exceptions,separators=(',',':')).encode())
        return result,values
    def file(self,row,path):
        data=path.read_bytes()
        require(len(data)==row['size_bytes'] and digest(data)==row['sha256'],'Source hash or length mismatch: '+str(path))
        require(data.endswith(b'\n') and b'\r' not in data and b'"' not in data and b'\0' not in data,'Unsupported CSV byte syntax')
        lines=data[:-1].split(b'\n');header=lines[0].split(b',');matrix=[x.split(b',') for x in lines[1:]]
        require(all(len(x)==len(header) for x in matrix),'Ragged CSV row')
        n=len(matrix);columns=list(zip(*matrix));del matrix,lines,data
        rid=columns[header.index(b'row_id')]
        stride=next((i for i in range(1,n) if rid[i]==rid[0]),n)
        member=row['member'];reference=None
        if member.endswith('/predictions_mean.csv'):
            candidate=member.replace('/predictions_mean.csv','/predictions_by_seed.csv')
            ref=self.references.get(candidate)
            if ref and len(ref['values'])%n==0:
                model=columns[header.index(b'model')]
                if ref['row_ids'][:n]==rid and ref['models'][:n]==model:
                    reference=candidate
        entries=[];floatvalues=None
        for name,tokens in zip(header,columns):
            if name in {b'prediction',b'target',b'rep1_target',b'rep2_target'}:
                entry,values=self.float_column(tokens,reference if name==b'prediction' else None)
                if name==b'prediction':floatvalues=values
            else:entry=self.token_column(tokens,stride)
            entry['name']=name.decode();entries.append(entry)
        if member.endswith('/predictions_by_seed.csv'):
            self.references[member]={'values':floatvalues,'row_ids':rid,'models':columns[header.index(b'model')]}
        elif reference:del self.references[reference]
        return {k:row[k] for k in ['member','sha256','size_bytes','role']}|{'rows':n,'header':','.join(x.decode() for x in header),'columns':entries,'line_ending':'LF','final_newline':True}

class Decoder:
    def __init__(self,z,manifest):self.z=z;self.manifest=manifest;self.files={x['member']:x for x in manifest['files']};self.float_cache={};self.blob_cache={}
    def blob(self,h):
        if h not in self.blob_cache:
            raw=lzma.decompress(self.z.read('blobs/'+h+'.xz'))
            require(digest(raw)==h,'Corrupt encoded column')
            self.blob_cache[h]=raw
        return self.blob_cache[h]
    def floating(self,member,col):
        key=(member,col['name'])
        if key in self.float_cache:return self.float_cache[key]
        words=unplanes(self.blob(col['payload']),'<u8')
        require(len(words)==col['n'],'Corrupt numeric column length')
        if 'mean_reference' in col:
            ref=col['mean_reference'];refcol=next(c for c in self.files[ref]['columns'] if c['name']=='prediction')
            values=self.floating(ref,refcol)
            words^=mean_predictor(values,col['n']).view('<u8')
        result=words.view('<f8');self.float_cache[key]=result
        return result
    def tokens(self,member,col,n):
        kind=col['kind']
        if kind=='constant':return [col['token'].encode('utf-8')]*n
        if kind=='dictionary':
            d=self.blob(col['dictionary']).split(b'\n');codes=unplanes(self.blob(col['codes']),col['dtype'])
            require(len(codes)==col['period'],'Corrupt metadata column length')
            return [d[i] for i in codes]*col['repeat']
        if kind=='float64':
            a=self.floating(member,col);tokens=[str(float(x)).encode('ascii') for x in a]
            if 'exceptions' in col:
                for i,value in json.loads(self.blob(col['exceptions'])).items():tokens[int(i)]=value.encode('ascii')
            return tokens
        raise ValueError('Unknown column encoding '+kind)
    def file_bytes(self,row):
        cols=[self.tokens(row['member'],c,row['rows']) for c in row['columns']]
        data=row['header'].encode()+b'\n'+b''.join(b','.join(cells)+b'\n' for cells in zip(*cols))
        require(len(data)==row['size_bytes'] and digest(data)==row['sha256'],'Exact evidence reconstruction failed: '+row['member'])
        # Numeric references are needed only until a matching mean file is read.
        if row['member'].endswith('/predictions_mean.csv'):
            ref=row['member'].replace('/predictions_mean.csv','/predictions_by_seed.csv')
            self.float_cache.pop((ref,'prediction'),None)
        self.blob_cache.clear()
        self.float_cache.pop((row['member'],'prediction'),None) if not row['member'].endswith('/predictions_by_seed.csv') else None
        return data

def encode(args):
    started=time.time();source=json.loads(args.manifest.read_text())
    # By-seed before mean enables an exact reversible arithmetic predictor.
    ordered=sorted(source['files'],key=lambda x:(str(PurePosixPath(x['member']).parent),0 if x['member'].endswith('/predictions_by_seed.csv') else 1,x['member']))
    files=[];args.output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(args.output,'w',zipfile.ZIP_STORED,allowZip64=True) as z:
        enc=Encoder(z)
        for i,row in enumerate(ordered,1):
            files.append(enc.file(row,path_for(row,args.work_root,args.old_root)))
            if i%10==0 or i==len(ordered):print(json.dumps({'encoded_files':i,'of':len(ordered),'bytes_written':z.fp.tell(),'elapsed_seconds':round(time.time()-started,2)}),flush=True)
        manifest={'format':FORMAT,'restore_strip_prefix':'PaD/','source_manifest_sha256':digest(args.manifest.read_bytes()),'original_file_count':len(files),'original_total_bytes':sum(x['size_bytes'] for x in files),'original_stream_bytes':source['stream_bytes'],'original_stream_sha256':source['stream_sha256'],'files':files,'blobs':enc.blobs,'encoding_stats':enc.stats,'numeric_precision':'All original float64 bits plus verbatim decimal exceptions; every full original CSV is SHA-256 checked after reconstruction.','derivation':'Mean columns use a deterministic seed-mean predictor plus a bit-exact XOR correction; no derived value is silently substituted.'}
        z.writestr('manifest.json',json.dumps(manifest,ensure_ascii=False,separators=(',',':')).encode())
    report={'status':'ENCODED_AWAITING_ROUNDTRIP','capsule':str(args.output),'capsule_bytes':args.output.stat().st_size,'capsule_sha256':digest(args.output.read_bytes()),'original_files':len(files),'original_bytes':manifest['original_total_bytes'],'original_stream_bytes':source['stream_bytes'],'encoding_stats':enc.stats,'seconds':time.time()-started}
    dump(args.output.with_suffix('.encoding.json'),report);print(json.dumps(report,indent=2))

def decode(args):
    started=time.time();records=[];written=0
    with zipfile.ZipFile(args.capsule) as z:
        m=json.loads(z.read('manifest.json'));require(m['format']==FORMAT,'Unsupported capsule format')
        dec=Decoder(z,m)
        for i,row in enumerate(m['files'],1):
            data=dec.file_bytes(row);status='verified_stream'
            if args.command=='decode':
                status=safe_restore_file(args.output,row['member'],data,row['sha256'])
                if status=='restored':written+=1
            records.append({'member':row['member'],'bytes':len(data),'sha256':row['sha256'],'status':status})
            del data
            if i%10==0 or i==len(m['files']):print(json.dumps({'verified_files':i,'of':len(m['files']),'elapsed_seconds':round(time.time()-started,2)}),flush=True)
    report={'format':FORMAT,'status':'PASS','operation':args.command,'capsule_bytes':args.capsule.stat().st_size,'capsule_sha256':digest(args.capsule.read_bytes()),'files_verified':len(records),'files_written':written,'restored_bytes':sum(x['bytes'] for x in records),'all_files_byte_exact':True,'seconds':time.time()-started,'files':records}
    if args.report:dump(args.report,report)
    print(json.dumps({k:v for k,v in report.items() if k!='files'},indent=2))

def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('encode');p.add_argument('--manifest',type=Path,required=True);p.add_argument('--work-root',type=Path,required=True);p.add_argument('--old-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    for name in ['decode','verify']:
        p=sub.add_parser(name);p.add_argument('--capsule',type=Path,required=True);p.add_argument('--report',type=Path)
        if name=='decode':p.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();encode(args) if args.command=='encode' else decode(args)
if __name__=='__main__':main()
