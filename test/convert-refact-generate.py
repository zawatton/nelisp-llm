#!/usr/bin/env python3
"""Execute b13726 RefactModel.set_gguf_parameters on generated inputs.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/refact.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
model_class = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                   and n.name == 'RefactModel')
method = next(n for n in model_class.body if isinstance(n, ast.FunctionDef)
              and n.name == 'set_gguf_parameters')
method.decorator_list = []
for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    arg.annotation = None
method.returns = None

class Writer:
    def __init__(self): self.calls = []
    def __getattr__(self, name):
        def add(*args): self.calls.append([name, *args])
        return add
class Reference: pass
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
             str(source), 'exec'), scope)
Reference.set_gguf_parameters = scope['set_gguf_parameters']

def execute(case):
    model = Reference()
    model.hparams = case['hparams']
    model.block_count = case['block_count']
    model.ftype = case['file_type']
    model.gguf_writer = Writer()
    try: model.set_gguf_parameters()
    except Exception as exc: return {'error': f'{type(exc).__name__}: {exc}'}
    return {'operations': model.gguf_writer.calls}

cases = []
base = {'n_embd': 768, 'n_positions': 2048, 'n_head': 12,
        'layer_norm_epsilon': 1e-5}
def add(label, hparams, block_count, file_type):
    case = {'label': label, 'hparams': hparams, 'block_count': block_count,
            'file_type': file_type}
    case['expected'] = execute(case)
    cases.append(case)

for hidden in [0, 1, 2, 3, 95, 96, 97, 191, 192, 193, 256, 511, 512, 513,
               768, 1024, 4096, -1, -2, -96, -257]:
    add(f'boundary-{hidden}', {**base, 'n_embd': hidden}, 0, 'MOSTLY_F16')
for key in base:
    h = dict(base); del h[key]
    add(f'missing-{key}', h, 4, 'MOSTLY_F16')

rng = random.Random(0xB13726)
for seed in range(32):
    rng.seed(0xB13726 + seed)
    for index in range(40):
        h = {'n_embd': rng.choice([-2049, -1024, -257, -1, 0, 1, 2, 64, 128,
                                   192, 256, 512, 768, 1024, 2048, 4096]),
             'n_positions': rng.choice([0, 1, 64, 512, 2048, 8192, 32768]),
             'n_head': rng.choice([1, 2, 4, 8, 12, 16, 32]),
             'layer_norm_epsilon': rng.choice([0.0, 1e-3, 1e-5, 1e-6])}
        if rng.random() < 0.2: h.pop('n_embd')
        if rng.random() < 0.2: h.pop('n_positions')
        if rng.random() < 0.2: h.pop('n_head')
        if rng.random() < 0.2: h.pop('layer_norm_epsilon')
        add(f'random-{seed}-{index}', h, rng.randrange(0, 64),
            rng.choice(['ALL_F32', 'MOSTLY_F16', 'MOSTLY_BF16', 'MOSTLY_Q8_0']))

out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} Refact parameter cases from b13726 source')
