#!/usr/bin/env python3
"""Execute b13726 Mamba2Model.set_gguf_parameters on generated inputs.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

source = Path('/tmp/llama-ref/src/conversion/mamba.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
model_class = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                   and n.name == 'Mamba2Model')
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
class Reference:
    def find_hparam(self, keys, optional=False):
        key = next((key for key in keys if key in self.hparams), None)
        if key is not None: return self.hparams[key]
        if optional: return None
        raise KeyError(f'could not find any of: {keys}')
falcon_h1 = object()
scope = {'gguf': SimpleNamespace(MODEL_ARCH=SimpleNamespace(FALCON_H1=falcon_h1))}
exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
             str(source), 'exec'), scope)
Reference.set_gguf_parameters = scope['set_gguf_parameters']

def execute(case):
    model = Reference()
    model.hparams = case['hparams']
    model.model_arch = falcon_h1 if case['model_arch'] == 'FALCON_H1' else object()
    model.d_model = case['d_model']
    model.d_inner = case['d_inner']
    model.expand = case['expand']
    model.n_group = case['n_group']
    model.block_count = case['block_count']
    model.ftype = case['file_type']
    model.gguf_writer = Writer()
    try: model.set_gguf_parameters()
    except Exception as exc: return {'error': f'{type(exc).__name__}: {exc}'}
    return {'operations': model.gguf_writer.calls}

cases = []
def add(label, hparams, arch, d_model, d_inner, expand, group, count, file_type):
    case = {'label': label, 'hparams': hparams, 'model_arch': arch,
            'd_model': d_model, 'd_inner': d_inner, 'expand': expand,
            'n_group': group, 'block_count': count, 'file_type': file_type}
    case['expected'] = execute(case)
    cases.append(case)

add('base', {}, 'MAMBA2', 128, 256, 2, 1, 24, 'MOSTLY_F16')
add('custom', {'conv_kernel': 3, 'state_size': 64, 'mamba_d_head': 32,
               'layer_norm_epsilon': 1e-6}, 'MAMBA2', 256, 512, 2, 4, 48, 'MOSTLY_BF16')
add('zero-options-default', {'conv_kernel': 0, 'state_size': 0,
                             'mamba_d_head': 0, 'layer_norm_epsilon': 0.0},
    'MAMBA2', 128, 256, 2, 1, 2, 'ALL_F32')
add('inner-mismatch', {}, 'MAMBA2', 128, 255, 2, 1, 2, 'MOSTLY_F16')
add('head-divisibility-failure', {'mamba_d_head': 48},
    'MAMBA2', 128, 256, 2, 1, 2, 'MOSTLY_F16')
add('falcon-h1-bypasses-assertions', {'mamba_d_head': 48},
    'FALCON_H1', 128, 255, 2, 1, 2, 'MOSTLY_F16')

rng = random.Random(0xB13726)
for seed in range(32):
    rng.seed(0xB13726 + seed)
    for index in range(40):
        d_model = rng.choice([32, 64, 128, 256, 512, 768, 1024])
        expand = rng.choice([1, 2, 3, 4])
        d_inner = d_model * expand
        if rng.random() < 0.18: d_inner += rng.choice([1, 8, 16])
        h = {'conv_kernel': rng.choice([None, 0, 2, 4, 8]),
             'state_size': rng.choice([None, 0, 16, 64, 128, 256]),
             'mamba_d_head': rng.choice([None, 0, 16, 32, 64, 128]),
             'head_dim': rng.choice([16, 32, 64, 128]),
             'layer_norm_epsilon': rng.choice([None, 0.0, 1e-5, 1e-6])}
        if rng.random() < 0.2: h.pop('conv_kernel')
        if rng.random() < 0.2: h.pop('state_size')
        if rng.random() < 0.2: h.pop('mamba_d_head')
        if rng.random() < 0.2: h.pop('layer_norm_epsilon')
        arch = rng.choice(['MAMBA2', 'FALCON_H1'])
        add(f'random-{seed}-{index}', h, arch, d_model, d_inner, expand,
            rng.choice([1, 2, 4, 8]), rng.randrange(0, 64),
            rng.choice(['ALL_F32', 'MOSTLY_F16', 'MOSTLY_BF16', 'MOSTLY_Q8_0']))

out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} Mamba2 parameter cases from b13726 source')
