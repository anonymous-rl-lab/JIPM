"""Losslessly transcode measured features; restore and validate the original CSV/GZIP bytes."""
import argparse
import gzip
import hashlib
import json
import lzma
from pathlib import Path

import numpy as np
import pandas as pd


def pack(source, target):
    df = pd.read_csv(source, float_precision='round_trip')
    assert df.to_csv(index=False).encode() == gzip.decompress(source.read_bytes())
    assert df.columns.tolist()[:2] == ['pair_id','n_constructs']
    values = np.ascontiguousarray(df.iloc[:,2:].to_numpy().T, dtype='<f8')
    data = values.view('u1').reshape(values.shape+(8,)).transpose(0,2,1).tobytes()
    info = json.dumps({'columns':df.columns.to_list(), 'pairs':df.pair_id.tolist(),
          'constructs':df.n_constructs.tolist(), 'sha256':hashlib.sha256(source.read_bytes()).hexdigest()},
           separators=(',',':')).encode()
    target.write_bytes(lzma.compress(len(info).to_bytes(8,'little')+info+data,preset=5))


def unpack(source, target):
    stream = lzma.decompress(source.read_bytes())
    n = int.from_bytes(stream[:8],'little')
    meta = json.loads(stream[8:8+n])
    k = len(meta['columns'])-2
    rows = len(meta['pairs'])
    bits = np.frombuffer(stream[8+n:],dtype='u1').reshape(k,8,rows).transpose(0,2,1)
    floats = np.ascontiguousarray(bits).view('<f8').reshape(k,rows).T
    df = pd.DataFrame(floats,columns=meta['columns'][2:])
    df.insert(0,'n_constructs',meta['constructs'])
    df.insert(0,'pair_id',meta['pairs'])
    df.to_csv(target,index=False,compression={'method':'gzip','mtime':0})
    if hashlib.sha256(target.read_bytes()).hexdigest()!=meta['sha256']:
        raise ValueError('Original measured feature table SHA256 verification failed')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['pack','unpack'])
    p.add_argument('source', type=Path)
    p.add_argument('target', type=Path)
    a=p.parse_args()
    (pack if a.mode=='pack' else unpack)(a.source,a.target)
