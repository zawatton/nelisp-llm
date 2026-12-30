#!/usr/bin/env python3
"""Execute b13726 BloomModel.set_gguf_parameters over generated inputs.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/bloom.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
model_class = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                   and n.name == 'BloomModel')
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
base = {'hidden_size': 768, 'n_head': 12, 'layer_norm_epsilon': 1e-5}
def add(label, hparams, block_count, file_type):
    case = {'label': label, 'hparams': hparams, 'block_count': block_count,
            'file_type': file_type}
    case['expected'] = execute(case)
    cases.append(case)

add('primary-keys', {**base, 'seq_length': 2048}, 24, 'MOSTLY_F16')
add('legacy-embed-current-head', {'n_embed': 1024, 'num_attention_heads': 16,
                                  'layer_norm_epsilon': 1e-6}, 32, 'MOSTLY_BF16')
add('current-embed-legacy-head', {'hidden_size': 256, 'n_embed': 777, 'n_head': 8,
                                  'num_attention_heads': 24, 'layer_norm_epsilon': 0.0},
    1, 'ALL_F32')
add('seq-length-null', {**base, 'seq_length': None}, 0, 'MOSTLY_Q8_0')
add('missing-heads', {'hidden_size': 768, 'layer_norm_epsilon': 1e-5}, 1, 'MOSTLY_F16')
add('missing-embeddings', {'n_head': 12, 'layer_norm_epsilon': 1e-5}, 1, 'MOSTLY_F16')
add('null-primary-heads', {**base, 'n_head': 12, 'num_attention_heads': None}, 1, 'MOSTLY_F16')
add('null-primary-embedding', {**base, 'hidden_size': None, 'n_embed': 64}, 1, 'MOSTLY_F16')
add('missing-epsilon', {'hidden_size': 768, 'n_head': 12}, 1, 'MOSTLY_F16')

rng = random.Random(0xB13726)
for seed in range(32):
    rng.seed(0xB13726 + seed)
    for index in range(40):
        h = {'hidden_size': rng.choice([None, 8, 16, 32, 64, 128, 256, 768, 1024, 4096]),
             'n_embed': rng.choice([8, 16, 32, 64, 128, 512, 2048]),
             'n_head': rng.choice([None, 1, 2, 4, 8, 12, 16, 32]),
             'num_attention_heads': rng.choice([None, 1, 2, 4, 8, 12, 16, 32]),
             'seq_length': rng.choice([None, 0, 64, 1024, 2048, 8192]),
             'layer_norm_epsilon': rng.choice([0.0, 1e-3, 1e-5, 1e-6])}
        for key in ('hidden_size', 'n_embed', 'n_head', 'num_attention_heads', 'seq_length'):
            if rng.random() < 0.25: h.pop(key)
        if rng.random() < 0.2: h.pop('layer_norm_epsilon')
        add(f'random-{seed}-{index}', h, rng.randrange(0, 64),
            rng.choice(['ALL_F32', 'MOSTLY_F16', 'MOSTLY_BF16', 'MOSTLY_Q8_0']))

out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} Bloom parameter cases from b13726 source')
