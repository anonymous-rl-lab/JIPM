#!/usr/bin/env python3
"""Lossless target-table serialization for evidence codec v2, not model fitting.

The target CSV identity rows already exist in the prediction ledger. Only gene
symbols, construct counts, binary64 target columns and exact decimal exceptions
need additional storage. All reconstructed CSV bytes remain SHA-256 checked by
the containing ledger. These functions mutate only an in-memory metadata copy.
"""
from __future__ import annotations
import base64
import csv
import hashlib
import io
import numpy as np

FORMAT = 'PARPi exact target table v2'
TARGETS = ['rep1_target', 'rep2_target']
FIELDS = {'row_id', 'pair_id', 'hgnc_a', 'hgnc_b', 'gene_a', 'gene_b', 'group',
          'n_constructs', *TARGETS}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode_target_tables(metadata):
    for name, text in list(metadata['target_files'].items()):
        if not isinstance(text, str):
            raise ValueError('Expected unencoded target CSV text')
        reader = csv.DictReader(io.StringIO(text, newline=''))
        fields = reader.fieldnames
        if set(fields) != FIELDS:
            raise ValueError('Unexpected target columns')
        rows = list(reader)
        year = name.split('/')[1]
        ids = metadata['identities'][year]
        if len(rows) != len(ids):
            raise ValueError('Target/prediction identity count differs')
        symbols = {}
        for row, (row_id, a, b, group) in zip(rows, ids):
            a, b = metadata['genes'][a], metadata['genes'][b]
            if (row['row_id'] != str(row_id) or row['hgnc_a'] != a or row['hgnc_b'] != b
                    or row['pair_id'] != a + '|' + b or row['group'] != metadata['groups'][group]):
                raise ValueError('Target/prediction identity order differs')
            for gene, symbol in [(a, row['gene_a']), (b, row['gene_b'])]:
                if gene in symbols and symbols[gene] != symbol:
                    raise ValueError('Gene symbol is not consistent')
                symbols[gene] = symbol
        values = np.array([[float(row[k]) for row in rows] for k in TARGETS], dtype='<f8')
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite target')
        exceptions = {k: {str(i): row[k] for i, row in enumerate(rows)
                          if repr(float(values[j, i])) != row[k]} for j, k in enumerate(TARGETS)}
        bits = values.view('<u8').copy()
        bits[1] ^= bits[0]
        payload = np.ascontiguousarray(bits.view('u1').reshape(2, -1, 8).transpose(0, 2, 1)).tobytes()
        spec = {'format': FORMAT, 'fields': fields, 'year': year, 'n_rows': len(rows),
                'newline': '\r\n' if '\r\n' in text else '\n', 'symbols': symbols,
                'n_constructs': [row['n_constructs'] for row in rows],
                'numeric_sha256': sha(values.tobytes()), 'decimal_exceptions': exceptions,
                'binary64_xor_byteplanes_base64': base64.b64encode(payload).decode('ascii')}
        if decode_one(metadata, spec) != text:
            raise ValueError('Target table round-trip is not byte exact')
        metadata['target_files'][name] = spec


def decode_one(metadata, spec):
    if spec['format'] != FORMAT or set(spec['fields']) != FIELDS:
        raise ValueError('Unexpected compact target format')
    n = spec['n_rows']
    payload = base64.b64decode(spec['binary64_xor_byteplanes_base64'], validate=True)
    if len(payload) != 16 * n:
        raise ValueError('Wrong compact target length')
    bits = np.ascontiguousarray(np.frombuffer(payload, dtype='u1').reshape(2, 8, n).transpose(0, 2, 1)).view('<u8').reshape(2, n)
    bits[1] ^= bits[0]
    values = bits.view('<f8')
    if sha(values.tobytes()) != spec['numeric_sha256']:
        raise ValueError('Target binary64 differs')
    ids = metadata['identities'][spec['year']]
    if len(ids) != n or len(spec['n_constructs']) != n:
        raise ValueError('Target identity length differs')
    out = io.StringIO(newline='')
    writer = csv.DictWriter(out, fieldnames=spec['fields'], lineterminator=spec['newline'])
    writer.writeheader()
    for i, (row_id, a, b, group) in enumerate(ids):
        a, b = metadata['genes'][a], metadata['genes'][b]
        row = {'row_id': str(row_id), 'pair_id': a + '|' + b, 'hgnc_a': a, 'hgnc_b': b,
               'gene_a': spec['symbols'][a], 'gene_b': spec['symbols'][b],
               'group': metadata['groups'][group], 'n_constructs': spec['n_constructs'][i]}
        for j, key in enumerate(TARGETS):
            row[key] = spec['decimal_exceptions'][key].get(str(i), repr(float(values[j, i])))
        writer.writerow(row)
    return out.getvalue()


def decode_target_tables(metadata):
    for name, spec in list(metadata['target_files'].items()):
        if isinstance(spec, str):
            continue
        metadata['target_files'][name] = decode_one(metadata, spec)
