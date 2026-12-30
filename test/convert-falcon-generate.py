#!/usr/bin/env python3
"""Execute b13726 FalconModel parameter methods over generated inputs.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/falcon.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
model_class = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                   and n.name == 'FalconModel')
methods = [next(n for n in model_class.body if isinstance(n, ast.FunctionDef)
                and n.name == name) for name in ('get_n_head_kv', 'set_gguf_parameters')]
for method in methods:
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
exec(compile(ast.fix_missing_locations(ast.Module(body=methods, type_ignores=[])),
             str(source), 'exec'), scope)
Reference.get_n_head_kv = scope['get_n_head_kv']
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
defaults = {'num_attention_heads': 12, 'hidden_size': 768,
            'layer_norm_epsilon': 1e-5}
def add(label, hparams, rope, block_count, file_type):
    case = {'label': label, 'hparams': hparams, 'rope_parameters': rope,
            'block_count': block_count, 'file_type': file_type}
    case['expected'] = execute(case)
    cases.append(case)

add('base', {**defaults, 'num_kv_heads': 4}, {'rope_theta': 10000.0}, 32, 'MOSTLY_F16')
add('multi-query', {**defaults, 'multi_query': True, 'num_kv_heads': 8}, {}, 1, 'ALL_F32')
add('multi-query-new-architecture', {**defaults, 'multi_query': True,
                                     'new_decoder_architecture': True,
                                     'n_head': 16, 'n_head_kv': 2}, {}, 0, 'MOSTLY_BF16')
add('old-head-key', {'n_head': 8, 'hidden_size': 512, 'layer_norm_epsilon': 1e-6,
                     'n_head_kv': 2}, {'rope_theta': None}, 24, 'MOSTLY_Q8_0')
for key in ('hidden_size', 'layer_norm_epsilon'):
    h = dict(defaults); del h[key]
    add(f'missing-{key}', h, {}, 2, 'MOSTLY_F16')
add('missing-heads', {'hidden_size': 12, 'layer_norm_epsilon': 1e-5}, {}, 2, 'MOSTLY_F16')
add('null-primary-heads', {**defaults, 'num_attention_heads': None, 'n_head': 7}, {}, 2, 'MOSTLY_F16')
add('null-kv-fallback', {**defaults, 'num_kv_heads': None, 'n_head_kv': 3}, {}, 2, 'MOSTLY_F16')
add('missing-rope', dict(defaults), {}, 2, 'MOSTLY_F16')

rng = random.Random(0xB13726)
for seed in range(32):
    rng.seed(0xB13726 + seed)
    for index in range(40):
        h = {'num_attention_heads': rng.choice([None, 1, 2, 4, 8, 12, 16, 32]),
             'n_head': rng.choice([1, 2, 4, 8, 12, 16, 32]),
             'hidden_size': rng.choice([8, 16, 32, 64, 128, 256, 768, 1024, 4096]),
             'layer_norm_epsilon': rng.choice([0.0, 1e-3, 1e-5, 1e-6]),
             'multi_query': rng.choice([True, False, None]),
             'new_decoder_architecture': rng.choice([True, False, None]),
             'num_kv_heads': rng.choice([None, 0, 1, 2, 4, 8, 16]),
             'n_head_kv': rng.choice([None, 1, 2, 4, 8])}
        if rng.random() < 0.25: h.pop('num_attention_heads')
        if rng.random() < 0.2: h.pop('n_head')
        if rng.random() < 0.3: h.pop('num_kv_heads')
        if rng.random() < 0.2: h.pop('n_head_kv')
        theta = rng.choice([None, 0.0, 10000.0, 500000.0])
        rope = {} if rng.random() < 0.3 else {'rope_theta': theta}
        add(f'random-{seed}-{index}', h, rope, rng.randrange(0, 64),
            rng.choice(['ALL_F32', 'MOSTLY_F16', 'MOSTLY_BF16', 'MOSTLY_Q8_0']))

out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} Falcon parameter cases from b13726 source')
