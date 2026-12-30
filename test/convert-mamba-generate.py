#!/usr/bin/env python3
"""Execute b13726 MambaModel.set_gguf_parameters on generated inputs.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/mamba.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
model_class = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                   and n.name == 'MambaModel')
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
base = {'hidden_size': 768}
def add(label, hparams, block_count, file_type):
    case = {'label': label, 'hparams': hparams, 'block_count': block_count,
            'file_type': file_type}
    case['expected'] = execute(case)
    cases.append(case)

add('defaults', dict(base), 24, 'MOSTLY_F16')
add('aliases', {'d_model': 128, 'd_conv': 3, 'd_inner': 256, 'd_state': 8,
                'dt_rank': 5, 'rms_norm_eps': 1e-6, 'model_type': 'falcon_mamba'},
    12, 'MOSTLY_BF16')
add('zeros-use-defaults', {'hidden_size': 32, 'conv_kernel': 0,
                           'intermediate_size': 0, 'state_size': 0,
                           'time_step_rank': 0, 'layer_norm_epsilon': 0.0},
    1, 'ALL_F32')
add('custom-inner-valid', {'hidden_size': 32, 'intermediate_size': 64},
    0, 'MOSTLY_Q8_0')
add('invalid-inner', {'hidden_size': 32, 'intermediate_size': 63},
    2, 'MOSTLY_F16')
add('missing-model-dimension', {}, 2, 'MOSTLY_F16')

rng = random.Random(0xB13726)
for seed in range(32):
    rng.seed(0xB13726 + seed)
    for index in range(40):
        model = rng.choice([0, 1, 2, 8, 16, 32, 64, 128, 256, 512, 768, 1024])
        h = {'hidden_size': model,
             'd_model': rng.choice([16, 32, 64, 128, 256, 512]),
             'conv_kernel': rng.choice([None, 0, 2, 4, 8]),
             'd_conv': rng.choice([2, 3, 4, 8]),
             'intermediate_size': rng.choice([None, 0, 2*model, 2*model+1]),
             'd_inner': rng.choice([2*model, 2*model+2]),
             'state_size': rng.choice([None, 0, 8, 16, 64]),
             'time_step_rank': rng.choice([None, 0, 1, 4, 16]),
             'rms_norm_eps': rng.choice([None, 1e-3, 1e-5]),
             'layer_norm_epsilon': rng.choice([None, 0.0, 1e-5, 1e-6]),
             'model_type': rng.choice([None, 'mamba', 'falcon_mamba'])}
        for key in ('hidden_size', 'd_model', 'conv_kernel', 'd_conv',
                    'intermediate_size', 'd_inner', 'state_size',
                    'time_step_rank', 'rms_norm_eps', 'layer_norm_epsilon',
                    'model_type'):
            if key in h and rng.random() < 0.18: h.pop(key)
        add(f'random-{seed}-{index}', h, rng.randrange(0, 64),
            rng.choice(['ALL_F32', 'MOSTLY_F16', 'MOSTLY_BF16', 'MOSTLY_Q8_0']))

out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} Mamba parameter cases from b13726 source')
