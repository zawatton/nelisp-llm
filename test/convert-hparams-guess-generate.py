#!/usr/bin/env python3
"""Execute llama.cpp b13726 ModelBase.load_hparams_guess on generated loaders.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.
"""
import ast
import json
import random
import sys
import types
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/base.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
base = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ModelBase')
method = next(n for n in base.body if isinstance(n, ast.FunctionDef)
              and n.name == 'load_hparams_guess')
method.decorator_list = []
for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    arg.annotation = None
method.returns = None

class ModelBase:
    _hparams_loaders = []

scope = {'ModelBase': ModelBase}
exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
              str(source), 'exec'), scope)
reference = scope['load_hparams_guess']

class ProbeLoader:
    def __init__(self, rule): self.rule = rule
    def __call__(self, directory):
        return {'label': self.rule['label'], 'directory': directory,
                'payload': self.rule['payload']}

def execute(case):
    ModelBase._hparams_loaders = []
    calls = []
    def load_all_models():
        calls.append('load_all_models')
        for rule in case['lazy']:
            ModelBase._hparams_loaders.append((
                lambda directory, prefix=rule['prefix']: directory.startswith(prefix),
                ProbeLoader(rule)))
    conversion = types.ModuleType('conversion')
    conversion.load_all_models = load_all_models
    sys.modules['conversion'] = conversion
    for rule in case['initial']:
        ModelBase._hparams_loaders.append((
            lambda directory, prefix=rule['prefix']: directory.startswith(prefix),
            ProbeLoader(rule)))
    result = reference(case['directory'])
    return {'value': result, 'initializer_calls': calls}

cases = []
def add(label, directory, initial, lazy):
    item = {'name': label, 'directory': directory, 'initial': initial, 'lazy': lazy}
    item['expected'] = execute(item)
    cases.append(item)

add('loads-models-before-no-match', '/unknown/model', [], [])
add('lazy-registration-matches', '/checkpoint/model-a', [], [
    {'prefix': '/checkpoint', 'label': 'checkpoint-loader', 'payload': {'family': 'a'}}])
add('first-initial-match-wins', '/models/special/one', [
    {'prefix': '/models', 'label': 'broad', 'payload': {'rank': 0}},
    {'prefix': '/models/special', 'label': 'specific', 'payload': {'rank': 1}}], [
    {'prefix': '/models/special', 'label': 'late', 'payload': {'rank': 2}}])
add('first-match-returning-none-stops', '/none/model', [
    {'prefix': '/none', 'label': 'none', 'payload': None},
    {'prefix': '/none', 'label': 'later', 'payload': {'bad': True}}], [])

for seed in (419137, 608111, 377911, 128021, 949153, 781213, 500107, 245881):
    rng = random.Random(seed)
    for index in range(96):
        prefixes = ['/a', '/b', '/x/y', '/models/', '/remote/', '/']
        path = rng.choice(['/a/model', '/b/config', '/x/y/weights',
                           '/models/qwen', '/remote/repo', '/other'])
        def rules(group):
            return [{'prefix': rng.choice(prefixes), 'label': f'{group}{j}',
                     'payload': rng.choice([None, {'i': index, 'j': j}, [j, seed]])}
                    for j in range(rng.randrange(0, 6))]
        add(f'seed-{seed}-{index}', path, rules('i'), rules('l'))

Path(sys.argv[1]).write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} hparams-guess cases from b13726')
