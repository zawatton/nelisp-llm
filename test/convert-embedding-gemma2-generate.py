#!/usr/bin/env python3
"""Execute b13726 EmbeddingGemma2Model init/metadata/extra methods.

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
             if isinstance(node, ast.ClassDef) and node.name == 'EmbeddingGemma2Model')
methods = [next(node for node in klass.body
                if isinstance(node, ast.FunctionDef) and node.name == name)
           for name in ('__init__', 'set_gguf_parameters', 'generate_extra_tensors')]
for method in methods:
    for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
        arg.annotation = None
    method.returns = None
stub = ast.parse('''
class Gemma4Model:
    def __init__(self, hparams):
        self.hparams = hparams
        self.gguf_writer = Writer()
    def set_gguf_parameters(self):
        pass
    def _try_set_pooling_type(self):
        pass
    def generate_extra_tensors(self):
        return iter(())
class EmbeddingGemma2Model(Gemma4Model):
    pass
''')
stub.body[1].body = methods

class Writer:
    def __init__(self): self.calls = []
    def __getattr__(self, name):
        def add(*args): self.calls.append([name, *args])
        return add

scope = {'Writer': Writer}
exec(compile(ast.fix_missing_locations(stub), str(source), 'exec'), scope)

def execute(case):
    model = scope['EmbeddingGemma2Model'](case['hparams'])
    try:
        model.set_gguf_parameters()
        return {'hparams': model.hparams, 'calls': model.gguf_writer.calls,
                'extra_tensors': list(model.generate_extra_tensors())}
    except Exception as error:
        return {'error': f'{type(error).__name__}: {error}'}

cases = [
    {'label': 'ordinary', 'hparams': {'sliding_window': 128, 'embedding_dim': 256}},
    {'label': 'missing-sliding', 'hparams': {'embedding_dim': 128}},
    {'label': 'missing-embedding', 'hparams': {'sliding_window': 32}},
]
for seed in range(64):
    rng = random.Random(0xB13726 + seed)
    for index in range(16):
        hp = {'sliding_window': rng.choice([1, 64, 128, 256, 512]),
              'embedding_dim': rng.choice([64, 128, 256, 512, 768])}
        if rng.random() < .5: hp['num_kv_shared_layers'] = rng.randrange(0, 12)
        cases.append({'label': f'random-{seed}-{index}', 'hparams': hp})
for case in cases:
    try:
        case['expected'] = execute(case)
    except Exception as error:
        case['expected'] = {'error': f'{type(error).__name__}: {error}'}
Path(sys.argv[1]).write_text(json.dumps(cases), encoding='utf-8')
print(f'generated {len(cases)} EmbeddingGemma2 cases from b13726')
