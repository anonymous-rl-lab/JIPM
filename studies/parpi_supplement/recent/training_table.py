"""Lossless storage of the original six measured float64 columns and their row annotations."""
from io import BytesIO
import json
import lzma
import struct

import numpy as np
import pandas as pd

MEASUREMENTS = ['rho1', 'rho2', 'gamma1', 'gamma2', 'tau1', 'tau2']


def pack(source, destination):
    df = pd.read_csv(source, float_precision='round_trip')
    annotations = df.drop(columns=MEASUREMENTS).to_csv(index=False).encode()
    columns = json.dumps(df.columns.tolist()).encode()
    floats = np.ascontiguousarray(df[MEASUREMENTS].to_numpy().T, dtype='<f8')
    shuffled = floats.view('u1').reshape(len(MEASUREMENTS), len(df), 8).transpose(0, 2, 1).tobytes()
    parts = struct.pack('<QQ', len(annotations), len(columns)) + annotations + columns + shuffled
    destination.write_bytes(lzma.compress(parts, preset=5))


def unpack(source, destination):
    data = lzma.decompress(source.read_bytes())
    annotations_size, columns_size = struct.unpack_from('<QQ', data)
    columns_start = 16 + annotations_size
    values_start = columns_start + columns_size
    df = pd.read_csv(BytesIO(data[16:columns_start]))
    columns = json.loads(data[columns_start:values_start])
    raw = np.frombuffer(data, dtype='u1', offset=values_start).reshape(len(MEASUREMENTS), 8, len(df))
    floats = np.ascontiguousarray(raw.transpose(0, 2, 1)).view('<f8').reshape(len(MEASUREMENTS), len(df)).T
    df[MEASUREMENTS] = floats
    df[columns].to_csv(destination, index=False, float_format='%.17g', compression={'method': 'gzip', 'mtime': 0})
