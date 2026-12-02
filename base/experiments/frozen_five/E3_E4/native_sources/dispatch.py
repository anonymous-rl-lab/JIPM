"""Dispatch an explicit prediction task and evidence contract to its registered estimator."""
import argparse
import importlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def registry():
    tasks = {}
    for path in sorted((HERE / 'tasks').glob('*.json')):
        spec = json.loads(path.read_text())
        if spec['task'] in tasks:
            raise ValueError(f"Duplicate task ID {spec['task']}")
        tasks[spec['task']] = spec
    return tasks


def run(task, evidence, output):
    tasks = registry()
    if task not in tasks:
        raise ValueError(f'Unknown task {task}. Available: {", ".join(tasks)}')
    spec = tasks[task]
    required = set(spec['evidence'])
    if set(evidence) != required:
        raise ValueError(f'{task} accepts exactly {sorted(required)}, received {sorted(evidence)}')
    paths = {k: Path(v).resolve(strict=True) for k, v in evidence.items()}
    output = Path(output).resolve()
    if output in paths.values():
        raise ValueError('Output must be distinct from all evidence paths.')
    module_name, method = spec['handler'].split(':')
    if __package__:
        module = importlib.import_module('.' + module_name, __package__)
    else:
        module = importlib.import_module(module_name)
    getattr(module, method)(paths, output)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task', required=True)
    p.add_argument('--evidence', action='append', default=[], metavar='NAME=PATH')
    p.add_argument('--output', required=True, type=Path)
    a=p.parse_args()
    evidence={}
    for arg in a.evidence:
        name, sep, value=arg.partition('=')
        if not sep or not name or not value or name in evidence:
            p.error(f'Invalid or duplicate evidence argument: {arg}')
        evidence[name]=value
    run(a.task,evidence,a.output)

if __name__=='__main__':
    main()
