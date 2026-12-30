#!/usr/bin/env python3
"""Execute b13726 Gemma3NModel.__init__ on varied hparams.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/gemma.py')
tree = ast.parse(source.read_text(encoding='utf-8'))
child = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Gemma3NModel')
init = next(n for n in child.body if isinstance(n, ast.FunctionDef) and n.name == '__init__')
init.decorator_list = []
for arg in (*init.args.posonlyargs, *init.args.args, *init.args.kwonlyargs):
    arg.annotation = None
init.returns = None
classes = ast.parse('''
class Gemma3Model:
    def __init__(self, hparams): self.hparams = hparams
class Gemma3NModel(Gemma3Model):
    pass
''')
classes.body[-1].body = [init]

class Tensor:
    def __init__(self): self.shape = (0,)
    def numel(self): return 0

scope = {'torch': type('Torch', (), {'Tensor': Tensor})}
exec(compile(ast.fix_missing_locations(classes), str(source), 'exec'), scope)

def execute(hparams):
    try:
        model = scope['Gemma3NModel'](hparams)
    except Exception as error:
        return {'error': f'{type(error).__name__}: {error}'}
    return {'altup_proj_numel': [x.numel() for x in model._altup_proj],
            'altup_unembd_numel': [x.numel() for x in model._altup_unembd]}

cases = [{'label': 'supported', 'hparams': {'altup_num_inputs': 4}},
         {'label': 'missing', 'hparams': {}},
         {'label': 'unsupported-3', 'hparams': {'altup_num_inputs': 3}},
         {'label': 'bool-false', 'hparams': {'altup_num_inputs': False}},
         {'label': 'float-four', 'hparams': {'altup_num_inputs': 4.0}}]
for seed in range(64):
    rng = random.Random(0xB13726 + seed)
    for index in range(16):
        hparams = {}
        if rng.random() < .9:
            hparams['altup_num_inputs'] = rng.choice([None, 0, 1, 3, 4, 4.0, 5, False, True, '4'])
        cases.append({'label': f'random-{seed}-{index}', 'hparams': hparams})
for case in cases: case['expected'] = execute(case['hparams'])
Path(sys.argv[1]).write_text(json.dumps(cases), encoding='utf-8')
print(f'generated {len(cases)} Gemma3n initialization cases from b13726 source')
