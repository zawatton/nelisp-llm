#!/usr/bin/env python3
"""Execute b13726 ModelBase.register_hparams_loader for parity cases.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/base.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
base = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ModelBase')
method = next(n for n in base.body if isinstance(n, ast.FunctionDef)
              and n.name == 'register_hparams_loader')
method.decorator_list = []
for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    arg.annotation = None
method.returns = None
class ModelBase:
    _hparams_loaders = []
scope = {'ModelBase': ModelBase, 'HparamsLoader': object}
exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
              str(source), 'exec'), scope)
reference = scope['register_hparams_loader']

class Probe:
    def __init__(self, label): self.label = label
    def __call__(self, _value): return False

def execute(case):
    ModelBase._hparams_loaders = []
    returned = []
    for item in case['registrations']:
        matcher = Probe(item['matcher'])
        loader = Probe(item['loader'])
        result = reference(ModelBase, matcher)(loader)
        returned.append(result is loader)
    return {'registrations': [[matcher.label, loader.label]
                              for matcher, loader in ModelBase._hparams_loaders],
            'returned_same_loader': returned}

cases = []
def add(label, registrations):
    item = {'name': label, 'registrations': registrations}
    item['expected'] = execute(item)
    cases.append(item)

add('no-loaders', [])
add('ordered-loaders', [{'matcher': 'm0', 'loader': 'l0'},
                        {'matcher': 'm1', 'loader': 'l1'},
                        {'matcher': 'm2', 'loader': 'l2'}])
add('duplicate-functions-keep-entries', [{'matcher': 'same', 'loader': 'loader'},
                                         {'matcher': 'same', 'loader': 'loader'}])

for seed in (892337, 175327, 461137, 683393, 902741, 238711, 788251, 330227):
    rng = random.Random(seed)
    for index in range(96):
        registrations = [{'matcher': f'm{rng.randrange(12)}',
                          'loader': f'l{rng.randrange(14)}'}
                         for _ in range(rng.randrange(0, 14))]
        add(f'seed-{seed}-{index}', registrations)

Path(sys.argv[1]).write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} hparams-loader decorator cases from b13726')
