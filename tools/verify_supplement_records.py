"""Verify and read the source records cited in v52, including compact tar members."""
import argparse
from collections import Counter
from contextlib import ExitStack
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
SIM = 'pad_synthetic_validation_v1/reference/'
REAL = 'pad_new_relation_v1/'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_records():
    """Check each historical member against its digest, opening each tar only once."""
    records = {}
    with (ROOT / 'audit/supplement_sources.tsv').open() as stream, ExitStack() as stack:
        archives = {}
        for row in csv.DictReader(stream, delimiter='\t'):
            path = ROOT / row['repository_path']
            if row['tar_member']:
                if path not in archives:
                    archives[path] = stack.enter_context(tarfile.open(path, 'r:*'))
                data = archives[path].extractfile(row['tar_member']).read()
            else:
                data = path.read_bytes()
            require(len(data) == int(row['bytes']) and hashlib.sha256(data).hexdigest() == row['sha256'],
                    'Historical source differs: ' + row['record'])
            require(row['record'] not in records, 'Repeated record: ' + row['record'])
            records[row['record']] = data
    require(len(records) == 130, "Expected the 130 source records in the release inventory")
    return records


def rows(records, name):
    data = records[name]
    if name.endswith('.gz'):
        data = gzip.decompress(data)
    return csv.DictReader(io.StringIO(data.decode('utf-8-sig')))


def check(records):
    costanzo = list(rows(records, 'yeast/evidence/evidence_Costanzo.csv'))
    tally = Counter()
    for row in costanzo:
        target = int(float(row['target']))
        require(target in (0, 1), 'Expected a binary Costanzo target')
        scores = [float(row[key+'_direction']) for key in ('V4', 'A_match')]
        require(all(s != 0 for s in scores), 'Unresolved tie in Costanzo comparisons')
        tally[tuple((s > 0) == bool(target) for s in scores)] += 1
    require(tally == {(True,True):610, (False,False):43, (True,False):1, (False,True):3},
            'Costanzo S5/S7 paired decisions differ')
    directed = [r for r in rows(records, REAL+'reference_control_results/direction_reference_tests.csv')
                if float(r['delta_log2']) == .5]
    pairs = [r for r in rows(records, REAL+'reference_control_results/pair_reference_ledger.csv')
             if float(r['delta_log2']) == .5]
    require(len({(r['pair_id'],r['orientation']) for r in directed}) == len(directed) == 772,
            'Unexpected reference directions')
    require(len({r['pair_id'] for r in pairs}) == len(pairs) == 386, 'Unexpected reference pairs')
    eligible = Counter({r['pair_id']:0 for r in pairs})
    for row in directed:
        require(row['pair_id'] in eligible and row['orientation'] in ('A_to_B','B_to_A'),
                'Unknown reference pair or orientation')
        eligible[row['pair_id']] += row['eligible'] == 'True'
    availability = Counter(eligible.values())
    require(availability == {2:55, 1:196, 0:135}, 'Reference availability counts differ')
    n_resolved = sum(r['resolved'] == 'True' for r in pairs)
    require(n_resolved == 0, 'Resolved-direction count differs')
    require(sum(r['effect_supported']=='True' for r in directed)==1 and
            sum(r['equivalence_supported']=='True' for r in directed)==0, 'Reference claims differ')
    pair_ids = {r['pair_id'] for r in pairs}
    seed_rows = list(rows(records, SIM+'results/seed_level_metrics.csv'))
    def group(row):
        return row['scenario'], row['seed']
    expected = {group(r):r for r in seed_rows}
    per_scenario = Counter(r['scenario'] for r in seed_rows)
    require(len(seed_rows)==len(expected)==70 and len(per_scenario)==7 and
            set(per_scenario.values())=={10}, 'Expected ten seeds in each of seven scenarios')
    seen = set()
    resolved = Counter()
    for row in rows(records, SIM+'results/all_pair_reference_calls.csv.gz'):
        key = (*group(row),row['pair_id'])
        require(key not in seen and group(row) in expected and row['pair_id'] in pair_ids,
                'Unknown or repeated simulation pair')
        seen.add(key)
        resolved[group(row)] += int(row['reference_direction']) != 0
    claims = set()
    for row in rows(records, SIM+'results/all_direction_claims.csv.gz'):
        pair = (*group(row),row['pair_id'])
        key = (*pair,row['orientation'])
        require(pair in seen and key not in claims and row['orientation'] in ('A_to_B','B_to_A'),
                'Unexpected simulated contrast')
        claims.add(key)
    require(len(seen)==70*386 and len(claims)==2*len(seen), 'Incomplete simulation ledgers')
    require(all(resolved[k]==int(r['n_reference_resolved']) and int(r['n_claims'])==1544
                for k,r in expected.items()), 'Seed metrics disagree with pair-level outcomes')
    return {'status':'PASS','historical_records_verified':len(records),
            'costanzo_paired':{'n':len(costanzo),'JIPM':tally[True, True] + tally[True, False],
                'matched_additive':tally[True, True] + tally[False, True],
                'repairs':tally[True, False],'losses':tally[False, True]},
            'reference_availability':{'pairs':len(pairs),'directions':len(directed),'eligible_directions':sum(eligible.values()),
                'both_eligible':availability[2],'one_eligible':availability[1],
                'neither_eligible':availability[0],'complete_directions':n_resolved},
            'reference_simulations':{'families':len(expected),'pair_rows':len(seen),'direction_rows':len(claims),
                'hypothesis_tests_per_direction':2,'seed_summaries_match_pair_outcomes':True}}


def simulate(records, output):
    """Stage the exact frozen source and its bound inputs in an independent workspace."""
    import pandas as pd
    workspace = output/'source'
    for key, data in records.items():
        scientific_input = key.startswith(SIM) and '/results/' not in key
        if scientific_input or key.startswith(REAL):
            path = workspace/key
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    source = workspace/SIM/'run_reference_simulation.py'
    log = output/'simulation.log'
    with log.open('w') as stream:
        subprocess.run([sys.executable,'-B',str(source)],cwd=source.parent,stdout=stream,stderr=subprocess.STDOUT,check=True)
    results = source.parent/'results'
    checked = {}
    for name in ['seed_level_metrics.csv','scenario_Monte_Carlo_summary.csv','all_direction_claims.csv.gz','all_pair_reference_calls.csv.gz']:
        kwargs = {'compression':'gzip'} if name.endswith('.gz') else {}
        reference = pd.read_csv(io.BytesIO(records[SIM+'results/'+name]), **kwargs)
        regenerated = pd.read_csv(results/name, **kwargs)
        pd.testing.assert_frame_equal(reference, regenerated, check_exact=False, rtol=1e-10, atol=1e-12)
        checked[name] = len(reference)
    return {'source':'original sealed reference simulation','checked_rows':checked,'rtol':1e-10,'atol':1e-12}


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('check','simulate'), nargs='?', default='check')
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    output = args.out.resolve()
    if output.is_relative_to(ROOT) or (output.exists() and (not output.is_dir() or any(output.iterdir()))):
        cli.error('Use a fresh output directory outside the repository')
    output.mkdir(parents=True, exist_ok=True)
    records = load_records()
    result = check(records)
    if args.mode=='simulate':
        result['rerun'] = simulate(records, output)
    result['mode'] = args.mode
    (output/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
