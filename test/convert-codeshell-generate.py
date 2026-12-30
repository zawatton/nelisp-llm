#!/usr/bin/env python3
"""Execute b13726 CodeShellModel.set_gguf_parameters on generated hparams.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.
"""
import ast
import json
import random
import sys
from enum import Enum
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/codeshell.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
model_class = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                   and n.name == 'CodeShellModel')
method = next(n for n in model_class.body if isinstance(n, ast.FunctionDef)
              and n.name == 'set_gguf_parameters')
method.decorator_list = []
for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    arg.annotation = None
method.returns = None

class RopeScalingType(Enum):
    LINEAR = 1
class GGUF:
    RopeScalingType = RopeScalingType
class Writer:
    def __init__(self): self.calls = []
    def __getattr__(self, name):
        def add(*args):
            normalized = [arg.name if isinstance(arg, Enum) else arg for arg in args]
            self.calls.append([name, *normalized])
        return add
class Reference:
    pass
scope = {'gguf': GGUF}
exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
             str(source), 'exec'), scope)
Reference.set_gguf_parameters = scope['set_gguf_parameters']

def execute(case):
    model = Reference()
    model.hparams = case['hparams']
    model.block_count = case['block_count']
    model.ftype = case['file_type']
    model.gguf_writer = Writer()
    try:
        model.set_gguf_parameters()
    except Exception as exc:
        return {'error': f'{type(exc).__name__}: {exc}'}
    return {'operations': model.gguf_writer.calls}

cases = []
def add(label, hparams, block_count, file_type):
    case = {'label': label, 'hparams': hparams, 'block_count': block_count,
            'file_type': file_type}
    case['expected'] = execute(case)
    cases.append(case)

base = {'n_positions': 2048, 'n_embd': 768, 'n_head': 12,
        'num_query_groups': 4, 'layer_norm_epsilon': 1e-5}
add('small', {**base, 'n_positions': 64, 'n_embd': 16, 'n_head': 2,
              'num_query_groups': 1}, 2, 'MOSTLY_F16')
add('large', {**base, 'n_positions': 32768, 'n_embd': 4096, 'n_head': 32,
              'num_query_groups': 8, 'layer_norm_epsilon': 1e-6}, 48, 'MOSTLY_BF16')
add('zero-fields', {**base, 'n_positions': 0, 'n_embd': 0, 'n_head': 0,
                    'num_query_groups': 0, 'layer_norm_epsilon': 0.0}, 0, 'ALL_F32')
for key in base:
    missing = dict(base)
    del missing[key]
    add(f'missing-{key}', missing, 4, 'MOSTLY_F16')

rng = random.Random(0xB13726)
for seed in range(32):
    rng.seed(0xB13726 + seed)
    for index in range(40):
        hidden = rng.choice([8, 16, 24, 32, 48, 64, 96, 128, 256, 512,
                             768, 1024, 2048, 4096])
        heads = rng.choice([1, 2, 4, 8, 12, 16, 24, 32])
        hparams = {'n_positions': rng.choice([0, 1, 64, 128, 2048, 8192, 32768]),
                   'n_embd': hidden, 'n_head': heads,
                   'num_query_groups': rng.choice([1, 2, 4, heads]),
                   'layer_norm_epsilon': rng.choice([1e-3, 1e-5, 1e-6, 0.0])}
        add(f'random-{seed}-{index}', hparams, rng.randrange(0, 64),
            rng.choice(['ALL_F32', 'MOSTLY_F16', 'MOSTLY_BF16', 'MOSTLY_Q8_0']))

out = Path(sys.argv[1])
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} CodeShell parameter cases from b13726 source')
