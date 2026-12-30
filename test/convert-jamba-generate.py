#!/usr/bin/env python3
"""Execute b13726 JambaModel.set_gguf_parameters for parity cases.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/jamba.py')
base_source = Path('/tmp/llama-ref/src/conversion/base.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
base_tree = ast.parse(base_source.read_text(encoding='utf-8'), filename=str(base_source))
jamba = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'JambaModel')
model_base = next(n for n in base_tree.body if isinstance(n, ast.ClassDef) and n.name == 'ModelBase')
methods = []
for owner, name in ((model_base, 'find_hparam'), (jamba, 'set_gguf_parameters')):
    method = next(n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == name)
    method.decorator_list = []
    for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
        arg.annotation = None
    method.returns = None
    methods.append(method)
base_node = ast.ClassDef(name='StubModelBase', bases=[ast.Name(id='object', ctx=ast.Load())],
                         keywords=[], body=[methods[0]], decorator_list=[])
child_node = ast.ClassDef(name='JambaModel', bases=[ast.Name(id='StubModelBase', ctx=ast.Load())],
                          keywords=[], body=[methods[1]], decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base_node, child_node], type_ignores=[])),
             str(source), 'exec'), scope)

class Writer:
    def __init__(self): self.calls = []
    def __getattr__(self, name):
        def add(*args): self.calls.append([name, *args])
        return add

def execute(case):
    model = scope['JambaModel']()
    model.hparams = case['hparams']
    model.block_count = case['block_count']
    model.ftype = case['file_type']
    model.gguf_writer = Writer()
    try: model.set_gguf_parameters()
    except Exception as exc: return {'error': f'{type(exc).__name__}: {exc}'}
    return {'operations': model.gguf_writer.calls}

cases = []
base = {
    'hidden_size': 768, 'mamba_expand': 2, 'num_key_value_heads': 4,
    'attn_layer_offset': 2, 'attn_layer_period': 3,
    'max_position_embeddings': 4096, 'intermediate_size': 2048,
    'num_attention_heads': 12, 'num_local_experts': 8,
    'num_experts_per_tok': 2,
}
def add(label, hparams, block_count, file_type='MOSTLY_F16'):
    case = {'label': label, 'hparams': hparams, 'block_count': block_count,
            'file_type': file_type}
    case['expected'] = execute(case)
    cases.append(case)

add('baseline', dict(base), 12)
add('all-defaults', {**base, 'max_position_embeddings': None,
    'mamba_d_conv': 0, 'mamba_d_state': 0, 'mamba_dt_rank': 0,
    'layer_norm_epsilon': 0.0}, 0, 'ALL_F32')
add('mamba-d-model-alias', {k:v for k,v in base.items() if k != 'hidden_size'} | {'mamba_d_model': 512}, 5)
add('context-alias', {k:v for k,v in base.items() if k != 'max_position_embeddings'} | {'n_ctx': 99}, 3)
add('norm-alias', {k:v for k,v in base.items() if k != 'num_local_experts'} |
    {'rms_norm_eps': 0.0001, 'num_experts': 7, 'num_experts_per_token': 3}, 8)
add('offset-at-block-count', {**base, 'attn_layer_offset': 4}, 4)
add('offset-after-block-count', {**base, 'attn_layer_offset': 9}, 4)
add('negative-offset', {**base, 'attn_layer_offset': -2}, 3)
add('zero-period-no-loop', {**base, 'attn_layer_offset': 6, 'attn_layer_period': 0}, 4)
add('zero-period-loop', {**base, 'attn_layer_offset': 1, 'attn_layer_period': 0}, 4)
for label, keys in (
    ('model-aliases', ('hidden_size', 'mamba_d_model')),
    ('context-aliases', ('max_position_embeddings', 'n_ctx')),
    ('expert-aliases', ('num_local_experts', 'num_experts')),
    ('expert-used-aliases', ('num_experts_per_tok', 'num_experts_per_token')),
):
    h = dict(base)
    for key in keys: h.pop(key, None)
    add(f'missing-{label}', h, 4)
for key in ('hidden_size', 'mamba_d_model', 'mamba_expand', 'num_key_value_heads',
            'attn_layer_offset', 'attn_layer_period', 'max_position_embeddings',
            'n_ctx', 'intermediate_size', 'num_attention_heads', 'num_local_experts',
            'num_experts', 'num_experts_per_tok', 'num_experts_per_token'):
    h = dict(base)
    h.pop(key, None)
    if key in ('mamba_d_model', 'n_ctx', 'num_experts', 'num_experts_per_token'):
        # The alternate key is not in the baseline, so its removal does not invalidate it.
        continue
    add(f'missing-{key}', h, 4)

for seed in range(32):
    rng = random.Random(0xB13726 + seed)
    for index in range(40):
        h = {
            'hidden_size': rng.choice([16, 64, 128, 256, 512, 768, 1024]),
            'mamba_expand': rng.choice([1, 2, 3, 4]),
            'num_key_value_heads': rng.randrange(0, 16),
            'attn_layer_offset': rng.randrange(-4, 14),
            'attn_layer_period': rng.choice([-3, -1, 0, 1, 2, 3, 5]),
            'max_position_embeddings': rng.choice([0, 64, 512, 2048, 4096, 32768]),
            'intermediate_size': rng.choice([0, 128, 512, 1024, 2048, 4096]),
            'num_attention_heads': rng.choice([1, 2, 4, 8, 12, 16, 32]),
            'num_local_experts': rng.randrange(0, 32),
            'num_experts_per_tok': rng.randrange(0, 8),
        }
        if rng.random() < 0.25: h['mamba_d_model'] = h.pop('hidden_size')
        for key, values in {
            'mamba_d_conv': [None, 0, 1, 4, 8],
            'mamba_d_state': [None, 0, 8, 16, 64],
            'mamba_dt_rank': [None, 0, 1, 16, 64],
            'layer_norm_epsilon': [None, 0.0, 1e-6, 1e-5],
        }.items():
            if rng.random() < 0.6: h[key] = rng.choice(values)
        if rng.random() < 0.3:
            h.pop('max_position_embeddings'); h['n_ctx'] = rng.choice([0, 128, 2048])
        if rng.random() < 0.3:
            h.pop('num_local_experts'); h['num_experts'] = rng.randrange(0, 32)
        if rng.random() < 0.3:
            h.pop('num_experts_per_tok'); h['num_experts_per_token'] = rng.randrange(0, 8)
        add(f'random-{seed}-{index}', h, rng.randrange(-2, 40),
            rng.choice(['ALL_F32', 'MOSTLY_F16', 'MOSTLY_BF16']))

out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} Jamba parameter cases from b13726 source')
