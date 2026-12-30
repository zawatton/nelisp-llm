#!/usr/bin/env python3
"""Execute b13726 Phi2Model.set_gguf_parameters on generated inputs.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/phi.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
model_class = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                   and n.name == 'Phi2Model')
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
    model.rope_parameters = case['rope_parameters']
    model.block_count = case['block_count']
    model.ftype = case['file_type']
    model.gguf_writer = Writer()
    try: model.set_gguf_parameters()
    except Exception as exc: return {'error': f'{type(exc).__name__}: {exc}'}
    return {'operations': model.gguf_writer.calls}

cases = []
base = {'hidden_size': 768, 'num_attention_heads': 12, 'n_positions': 2048,
        'layer_norm_epsilon': 1e-5}
def add(label, hparams, rope, block_count, file_type):
    case = {'label': label, 'hparams': hparams, 'rope_parameters': rope,
            'block_count': block_count, 'file_type': file_type}
    case['expected'] = execute(case)
    cases.append(case)

add('base', dict(base), {'partial_rotary_factor': 0.5}, 12, 'MOSTLY_F16')
add('legacy-keys', {'n_embd': 256, 'n_head': 8, 'max_position_embeddings': 1024,
                    'layer_norm_eps': 1e-6}, {'partial_rotary_factor': 1.0}, 24,
    'MOSTLY_BF16')
add('zero-heads', {**base, 'num_attention_heads': 0}, {'partial_rotary_factor': 0.25},
    0, 'ALL_F32')
add('negative-embedding', {**base, 'hidden_size': -65},
    {'partial_rotary_factor': 0.5}, 1, 'MOSTLY_Q8_0')
add('missing-rope', dict(base), {}, 2, 'MOSTLY_F16')
for key in ('hidden_size', 'num_attention_heads', 'n_positions', 'layer_norm_epsilon'):
    h = dict(base); del h[key]
    add(f'missing-{key}', h, {'partial_rotary_factor': 0.5}, 2, 'MOSTLY_F16')
add('zero-head-wins-over-epsilon',
    {**base, 'num_attention_heads': 0, 'layer_norm_epsilon': None},
    {'partial_rotary_factor': 0.5}, 2, 'MOSTLY_F16')

rng = random.Random(0xB13726)
for seed in range(32):
    rng.seed(0xB13726 + seed)
    for index in range(40):
        h = {'hidden_size': rng.choice([-1024, -257, -1, 0, 1, 16, 64, 128, 256,
                                        512, 768, 1024, 2048]),
             'n_embd': rng.choice([16, 32, 64, 128, 256, 512, 768]),
             'num_attention_heads': rng.choice([0, 1, 2, 4, 8, 12, 16, 32]),
             'n_head': rng.choice([1, 2, 4, 8, 12, 16]),
             'n_positions': rng.choice([0, 1, 64, 512, 2048, 8192]),
             'max_position_embeddings': rng.choice([128, 512, 2048, 4096]),
             'layer_norm_epsilon': rng.choice([1e-3, 1e-5, 1e-6, 0.0]),
             'layer_norm_eps': rng.choice([1e-5, 1e-6])}
        if rng.random() < 0.3: h.pop('hidden_size')
        if rng.random() < 0.3: h.pop('num_attention_heads')
        if rng.random() < 0.3: h.pop('n_positions')
        if rng.random() < 0.3: h.pop('layer_norm_epsilon')
        rope = {'partial_rotary_factor': rng.choice([0.0, 0.25, 0.5, 1.0])}
        if rng.random() < 0.1: rope.pop('partial_rotary_factor')
        add(f'random-{seed}-{index}', h, rope, rng.randrange(0, 64),
            rng.choice(['ALL_F32', 'MOSTLY_F16', 'MOSTLY_BF16', 'MOSTLY_Q8_0']))

out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} Phi-2 parameter cases from b13726 source')
