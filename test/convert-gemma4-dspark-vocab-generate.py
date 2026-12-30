#!/usr/bin/env python3
"""Execute b13726 Gemma4DSparkModel.set_vocab mask logic on varied inputs.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/gemma.py')
tree = ast.parse(source.read_text(encoding='utf-8'))
klass = next(node for node in tree.body
             if isinstance(node, ast.ClassDef) and node.name == 'Gemma4DSparkModel')
method = next(node for node in klass.body
              if isinstance(node, ast.FunctionDef) and node.name == 'set_vocab')
for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    arg.annotation = None
method.returns = None
stub = ast.parse('''
class DFlashModel:
    def __init__(self, hparams, dflash_config):
        self.hparams = hparams
        self.dflash_config = dflash_config
        self.gguf_writer = Writer()
    def set_vocab(self):
        pass
class Gemma4DSparkModel(DFlashModel):
    pass
''')
stub.body[1].body = [method]

class Writer:
    def __init__(self): self.calls = []
    def __getattr__(self, name):
        def record(*args): self.calls.append([name, *args])
        return record

scope = {'Writer': Writer}
exec(compile(ast.fix_missing_locations(stub), str(source), 'exec'), scope)

def execute(case):
    model = scope['Gemma4DSparkModel'](case['hparams'], case['dflash_config'])
    try:
        model.set_vocab()
        return {'calls': model.gguf_writer.calls}
    except Exception as error:
        return {'error': f'{type(error).__name__}: {error}'}

cases = [
    {'label': 'target-config-mask-id', 'hparams': {'mask_token_id': 3},
     'dflash_config': {'mask_token_id': 17}},
    {'label': 'hparam-mask-fallback', 'hparams': {'mask_token_id': 23},
     'dflash_config': {}},
    {'label': 'missing-mask-id', 'hparams': {}, 'dflash_config': {}},
    {'label': 'explicit-null-overrides-hparam', 'hparams': {'mask_token_id': 12},
     'dflash_config': {'mask_token_id': None}},
    {'label': 'zero-config-id', 'hparams': {}, 'dflash_config': {'mask_token_id': 0}},
    {'label': 'false-config-id', 'hparams': {}, 'dflash_config': {'mask_token_id': False}},
    {'label': 'string-config-id', 'hparams': {}, 'dflash_config': {'mask_token_id': 'MASK'}},
]
for seed in range(64):
    rng = random.Random(0xD5A4C + seed)
    for index in range(16):
        hp = {}
        config = {}
        if rng.random() < .6: hp['mask_token_id'] = rng.choice([0, 1, 7, 42, 'mask', False])
        if rng.random() < .6: config['mask_token_id'] = rng.choice([None, 0, 1, 9, 'mask', False])
        cases.append({'label': f'random-{seed}-{index}', 'hparams': hp,
                      'dflash_config': config})

for case in cases:
    case['expected'] = execute(case)
Path(sys.argv[1]).write_text(json.dumps(cases), encoding='utf-8')
print(f'generated {len(cases)} Gemma4 DSpark vocabulary cases from b13726')
