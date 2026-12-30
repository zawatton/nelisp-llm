#!/usr/bin/env python3
"""Execute b13726 StableLMModel.set_gguf_parameters on generated inputs.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/stablelm.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
model_class = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                   and n.name == 'StableLMModel')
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
def find_hparam(self, keys, optional=False):
    key = next((key for key in keys if key in self.hparams), None)
    if key is not None: return self.hparams[key]
    if optional: return None
    raise KeyError(f'could not find any of: {keys}')
Reference.find_hparam = find_hparam
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
             str(source), 'exec'), scope)
Reference.set_gguf_parameters = scope['set_gguf_parameters']

def execute(case):
    model = Reference()
    model.hparams = case['hparams']
    model.rope_parameters = case['rope_parameters']
    model.block_count = case['block_count']
    model.ftype = case['file_type']
    model.gguf_writer = Writer()
    try: model.set_gguf_parameters()
    except Exception as exc: return {'error': f'{type(exc).__name__}: {exc}'}
    return {'operations': model.gguf_writer.calls}

cases = []
defaults = {'max_position_embeddings': 2048, 'hidden_size': 768,
            'intermediate_size': 3072, 'num_attention_heads': 12,
            'num_key_value_heads': 4, 'use_parallel_residual': True,
            'layer_norm_eps': 1e-5}
rope_default = {'partial_rotary_factor': 0.5, 'rope_theta': 10000.0}
def add(label, hparams, rope, block_count, file_type):
    case = {'label': label, 'hparams': hparams, 'rope_parameters': rope,
            'block_count': block_count, 'file_type': file_type}
    case['expected'] = execute(case)
    cases.append(case)

add('base', dict(defaults), dict(rope_default), 12, 'MOSTLY_F16')
add('absent-rope-theta', dict(defaults), {'partial_rotary_factor': 1.0}, 24, 'MOSTLY_BF16')
add('null-rope-theta', dict(defaults), {'partial_rotary_factor': 0.25, 'rope_theta': None}, 1, 'ALL_F32')
add('zero-values', {**defaults, 'max_position_embeddings': 0, 'hidden_size': 0,
                    'intermediate_size': 0, 'num_attention_heads': 1,
                    'num_key_value_heads': 0, 'use_parallel_residual': False,
                    'layer_norm_eps': 0.0}, {'partial_rotary_factor': 0.0,
                                             'rope_theta': 0.0}, 0, 'ALL_F32')
add('alternate-norm', {**defaults, 'layer_norm_eps': None, 'norm_eps': 1e-6},
    dict(rope_default), 8, 'MOSTLY_Q8_0')
for key in defaults:
    missing = dict(defaults); del missing[key]
    add(f'missing-hparam-{key}', missing, dict(rope_default), 3, 'MOSTLY_F16')
for key in rope_default:
    missing = dict(rope_default); del missing[key]
    add(f'missing-rope-{key}', dict(defaults), missing, 3, 'MOSTLY_F16')
add('zero-heads', {**defaults, 'num_attention_heads': 0}, dict(rope_default), 2, 'MOSTLY_F16')
add('missing-both-norm', {k:v for k,v in defaults.items()
                          if k not in ('layer_norm_eps', 'norm_eps')},
    dict(rope_default), 2, 'MOSTLY_F16')

rng = random.Random(0xB13726)
for seed in range(32):
    rng.seed(0xB13726 + seed)
    for index in range(40):
        h = dict(defaults)
        h.update(max_position_embeddings=rng.choice([0, 1, 64, 2048, 32768]),
                 hidden_size=rng.choice([8, 16, 32, 64, 128, 256, 768, 1024, 4096]),
                 intermediate_size=rng.choice([0, 32, 128, 512, 2048, 4096, 11008]),
                 num_attention_heads=rng.choice([1, 2, 4, 8, 12, 16, 32]),
                 num_key_value_heads=rng.choice([1, 2, 4, 8, 12, 16]),
                 use_parallel_residual=rng.choice([True, False, None]),
                 layer_norm_eps=rng.choice([1e-3, 1e-5, 1e-6, 0.0, None]))
        if rng.random() < 0.5: h.pop('layer_norm_eps'); h['norm_eps'] = rng.choice([1e-5, 1e-6])
        rope = {'partial_rotary_factor': rng.choice([0.0, 0.25, 0.5, 1.0]),
                'rope_theta': rng.choice([None, 0.0, 10000.0, 500000.0])}
        if rng.random() < 0.2: rope.pop('rope_theta')
        add(f'random-{seed}-{index}', h, rope, rng.randrange(0, 64),
            rng.choice(['ALL_F32', 'MOSTLY_F16', 'MOSTLY_BF16', 'MOSTLY_Q8_0']))

out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} StableLM parameter cases from b13726 source')
