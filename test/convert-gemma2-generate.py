#!/usr/bin/env python3
"""Execute b13726 Gemma2Model.set_gguf_parameters over generated inputs.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/gemma.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
model_class = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                   and n.name == 'Gemma2Model')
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
    model.rope_parameters = case['rope_parameters']
    model.block_count = case['block_count']
    model.ftype = case['file_type']
    model.gguf_writer = Writer()
    try: model.set_gguf_parameters()
    except Exception as exc: return {'error': f'{type(exc).__name__}: {exc}'}
    return {'operations': model.gguf_writer.calls}

cases = []
base = {'max_position_embeddings': 8192, 'hidden_size': 3072,
        'intermediate_size': 24576, 'num_attention_heads': 24,
        'num_key_value_heads': 8, 'rms_norm_eps': 1e-6, 'head_dim': 128,
        'attn_logit_softcapping': 50.0, 'final_logit_softcapping': 30.0,
        'sliding_window': 4096}
def add(label, hparams, rope, block_count, file_type):
    case = {'label': label, 'hparams': hparams, 'rope_parameters': rope,
            'block_count': block_count, 'file_type': file_type}
    case['expected'] = execute(case)
    cases.append(case)

add('base', dict(base), {'rope_theta': 10000.0}, 28, 'MOSTLY_BF16')
add('kv-absent-no-rope', {k:v for k,v in base.items() if k != 'num_key_value_heads'},
    {}, 18, 'MOSTLY_F16')
for key in base:
    h = dict(base); del h[key]
    add(f'missing-{key}', h, {}, 2, 'MOSTLY_F16')
add('null-rope', dict(base), {'rope_theta': None}, 1, 'ALL_F32')

rng = random.Random(0xB13726)
for seed in range(32):
    rng.seed(0xB13726 + seed)
    for index in range(40):
        h = {'max_position_embeddings': rng.choice([0, 128, 2048, 8192, 32768]),
             'hidden_size': rng.choice([64, 128, 256, 512, 1024, 2048, 3072]),
             'intermediate_size': rng.choice([128, 512, 1024, 4096, 8192, 16384, 24576]),
             'num_attention_heads': rng.choice([1, 2, 4, 8, 12, 16, 24, 32]),
             'num_key_value_heads': rng.choice([None, 0, 1, 2, 4, 8, 16]),
             'rms_norm_eps': rng.choice([0.0, 1e-3, 1e-5, 1e-6]),
             'head_dim': rng.choice([16, 32, 64, 96, 128, 256]),
             'attn_logit_softcapping': rng.choice([0.0, 25.0, 50.0]),
             'final_logit_softcapping': rng.choice([0.0, 10.0, 30.0]),
             'sliding_window': rng.choice([0, 256, 1024, 4096, 8192])}
        if rng.random() < 0.2: h.pop('num_key_value_heads')
        theta = rng.choice([None, 0.0, 10000.0, 500000.0])
        rope = {} if rng.random() < 0.3 else {'rope_theta': theta}
        add(f'random-{seed}-{index}', h, rope, rng.randrange(0, 64),
            rng.choice(['ALL_F32', 'MOSTLY_F16', 'MOSTLY_BF16', 'MOSTLY_Q8_0']))

out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} Gemma2 parameter cases from b13726 source')
