#!/usr/bin/env python3
"""Fetch exact public PARPi counts/RNA sources, or verify already supplied files."""
from pathlib import Path
import argparse, hashlib, json, urllib.request

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--raw-dir',type=Path);p.add_argument('--download',action='store_true')
    p.add_argument('--include-live-hgnc',action='store_true',help='Optional original mapping re-audit; stop if the live HGNC release has changed.')
    a=p.parse_args();raw=a.raw_dir or a.root/'raw';raw.mkdir(parents=True,exist_ok=True)
    records=json.loads((a.root/'raw/PARPi_download_manifest.json').read_text())['sources']
    for entry in json.loads((a.root/'raw/RNA_HGNC_download_manifest.json').read_text()):
        if entry['name']=='hgnc_complete_set.txt' and not a.include_live_hgnc:continue
        records.append({**entry,'file':entry['name']})
    for rec in records:
        target=raw/rec['file']
        if not target.exists():
            if not a.download:raise SystemExit('Missing exact public source: '+str(target)+'; supply it or pass --download.')
            temporary=target.with_name(target.name+'.part')
            request=urllib.request.Request(rec['url'],headers={'User-Agent':'PaD-PARPi-reproducibility/1.0'})
            with urllib.request.urlopen(request,timeout=120) as response,temporary.open('wb') as f:
                while True:
                    block=response.read(4*1024*1024)
                    if not block:break
                    f.write(block)
            if temporary.stat().st_size!=rec['bytes'] or sha(temporary)!=rec['sha256']:
                raise ValueError('Downloaded source changed; partial file retained for diagnosis: '+str(temporary))
            temporary.replace(target)
        if target.stat().st_size!=rec['bytes'] or sha(target)!=rec['sha256']:raise ValueError('Source hash/size mismatch: '+str(target))
        print(json.dumps({'file':rec['file'],'bytes':rec['bytes'],'sha256':rec['sha256'],'status':'verified'}),flush=True)

if __name__=='__main__':main()
