#!/usr/bin/env python3
"""Execute b13726 MPTModel.set_gguf_parameters over generated inputs.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/mpt.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
model_class = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                   and n.name == 'MPTModel')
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
defaults = {'max_seq_len': 2048, 'd_model': 768, 'n_heads': 12}
attn_default = {'kv_n_heads': 4, 'clip_qkv': 0.0,
                'alibi': True, 'alibi_bias_max': 8.0}
def add(label, hparams, block_count, file_type):
    case = {'label': label, 'hparams': hparams, 'block_count': block_count,
            'file_type': file_type}
    case['expected'] = execute(case)
    cases.append(case)

add('base', {**defaults, 'attn_config': dict(attn_default)}, 12, 'MOSTLY_F16')
add('no-kv-no-clip', {**defaults, 'attn_config': {'clip_qkv': None, 'alibi': False}}, 1, 'ALL_F32')
add('zero-kv-is-false', {**defaults, 'attn_config': {'kv_n_heads': 0, 'clip_qkv': 2.0,
                                                     'alibi': 0, 'alibi_bias_max': -1}}, 0, 'MOSTLY_BF16')
add('empty-attention', {**defaults, 'attn_config': {'clip_qkv': None, 'alibi': False}}, 2, 'MOSTLY_Q8_0')
for key in defaults:
    h = dict(defaults); del h[key]
    add(f'missing-{key}', {**h, 'attn_config': dict(attn_default)}, 2, 'MOSTLY_F16')
for key in ('clip_qkv', 'alibi'):
    a = dict(attn_default); del a[key]
    add(f'missing-attn-{key}', {**defaults, 'attn_config': a}, 2, 'MOSTLY_F16')
add('missing-alibi-bias', {**defaults, 'attn_config': {'alibi': True, 'clip_qkv': None}}, 2, 'MOSTLY_F16')
add('missing-attn-config', dict(defaults), 2, 'MOSTLY_F16')

rng = random.Random(0xB13726)
for seed in range(32):
    rng.seed(0xB13726 + seed)
    for index in range(40):
        h = {'max_seq_len': rng.choice([0, 1, 64, 2048, 32768]),
             'd_model': rng.choice([8, 16, 32, 64, 128, 256, 768, 1024, 4096]),
             'n_heads': rng.choice([1, 2, 4, 8, 12, 16, 32])}
        attn = {'kv_n_heads': rng.choice([None, 0, 1, 2, 4, 8, 16]),
                'clip_qkv': rng.choice([None, 0.0, 1.0, 2.5]),
                'alibi': rng.choice([True, False, None, 0, 1])}
        if attn['alibi']: attn['alibi_bias_max'] = rng.choice([0.0, 1.0, 8.0, 16.0])
        if rng.random() < 0.25: attn.pop('kv_n_heads')
        if rng.random() < 0.15: attn.pop('clip_qkv')
        if rng.random() < 0.15: attn.pop('alibi')
        h['attn_config'] = attn
        add(f'random-{seed}-{index}', h, rng.randrange(0, 64),
            rng.choice(['ALL_F32', 'MOSTLY_F16', 'MOSTLY_BF16', 'MOSTLY_Q8_0']))

out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} MPT parameter cases from b13726 source')
