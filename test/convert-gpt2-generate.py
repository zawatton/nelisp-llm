#!/usr/bin/env python3
"""Execute b13726 GPT2Model.set_gguf_parameters over generated inputs.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/gpt2.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
model_class = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                   and n.name == 'GPT2Model')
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
base = {'n_ctx': 1024, 'n_embd': 768, 'n_head': 12,
        'layer_norm_epsilon': 1e-5}
def add(label, hparams, block_count, file_type):
    case = {'label': label, 'hparams': hparams, 'block_count': block_count,
            'file_type': file_type}
    case['expected'] = execute(case)
    cases.append(case)

add('base', dict(base), 12, 'MOSTLY_F16')
add('large', {'n_ctx': 32768, 'n_embd': 4096, 'n_head': 32,
              'layer_norm_epsilon': 1e-6}, 48, 'MOSTLY_BF16')
add('zero-values', {'n_ctx': 0, 'n_embd': 0, 'n_head': 0,
                    'layer_norm_epsilon': 0.0}, 0, 'ALL_F32')
for key in base:
    h = dict(base); del h[key]
    add(f'missing-{key}', h, 2, 'MOSTLY_F16')
add('null-head-and-epsilon', {**base, 'n_head': None,
                              'layer_norm_epsilon': None}, 1, 'MOSTLY_F16')

rng = random.Random(0xB13726)
for seed in range(32):
    rng.seed(0xB13726 + seed)
    for index in range(40):
        h = {'n_ctx': rng.choice([0, 1, 64, 128, 1024, 2048, 8192, 32768]),
             'n_embd': rng.choice([8, 16, 32, 64, 128, 256, 512, 768, 1024, 4096]),
             'n_head': rng.choice([1, 2, 4, 8, 12, 16, 24, 32]),
             'layer_norm_epsilon': rng.choice([0.0, 1e-3, 1e-5, 1e-6])}
        if rng.random() < 0.18: h.pop('n_ctx')
        if rng.random() < 0.18: h.pop('n_embd')
        if rng.random() < 0.18: h.pop('n_head')
        if rng.random() < 0.18: h.pop('layer_norm_epsilon')
        add(f'random-{seed}-{index}', h, rng.randrange(0, 64),
            rng.choice(['ALL_F32', 'MOSTLY_F16', 'MOSTLY_BF16', 'MOSTLY_Q8_0']))

out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} GPT-2 parameter cases from b13726 source')
