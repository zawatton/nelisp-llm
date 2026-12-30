#!/usr/bin/env python3
"""Execute b13726 Gemma4AssistantModel.set_gguf_parameters on varied inputs.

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
             if isinstance(node, ast.ClassDef) and node.name == 'Gemma4AssistantModel')
method = next(node for node in klass.body
              if isinstance(node, ast.FunctionDef) and node.name == 'set_gguf_parameters')
for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    arg.annotation = None
method.returns = None
stub = ast.parse('''
class Gemma4Model:
    def set_gguf_parameters(self):
        pass
class Gemma4AssistantModel(Gemma4Model):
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
    model = scope['Gemma4AssistantModel']()
    model.hparams = case['hparams']
    model.block_count = case['block_count']
    model.gguf_writer = Writer()
    try:
        model.set_gguf_parameters()
        return {'calls': model.gguf_writer.calls}
    except Exception as error:
        return {'error': f'{type(error).__name__}: {error}'}

cases = [{'label': 'small', 'hparams': {'backbone_hidden_size': 64}, 'block_count': 1},
         {'label': 'large', 'hparams': {'backbone_hidden_size': 4096}, 'block_count': 32},
         {'label': 'missing-backbone-size', 'hparams': {}, 'block_count': 8}]
for seed in range(64):
    rng = random.Random(0xB13726 + seed)
    for index in range(16):
        hp = {}
        if rng.random() < .9:
            hp['backbone_hidden_size'] = rng.choice([32, 64, 128, 256, 512, 1024, 4096])
        cases.append({'label': f'random-{seed}-{index}', 'hparams': hp,
                      'block_count': rng.randrange(0, 100)})
for case in cases:
    case['expected'] = execute(case)
Path(sys.argv[1]).write_text(json.dumps(cases), encoding='utf-8')
print(f'generated {len(cases)} Gemma4 Assistant parameter cases from b13726')
