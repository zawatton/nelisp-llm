#!/usr/bin/env python3
"""Execute b13726 GPTNeoXModel.set_gguf_parameters on generated hparams.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/gptneox.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
model_class = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                   and n.name == 'GPTNeoXModel')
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
    pass
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
             str(source), 'exec'), scope)
Reference.set_gguf_parameters = scope['set_gguf_parameters']

def execute(case):
    model = Reference()
    model.hparams = case['hparams']
    model.block_count = case['block_count']
    model.gguf_writer = Writer()
    try:
        model.set_gguf_parameters()
    except Exception as exc:
        return {'error': f'{type(exc).__name__}: {exc}'}
    return {'operations': model.gguf_writer.calls}

cases = []
def add(label, hparams, block_count=24):
    case = {'label': label, 'hparams': hparams, 'block_count': block_count}
    case['expected'] = execute(case)
    cases.append(case)

base = {'max_position_embeddings': 2048, 'hidden_size': 4096,
        'intermediate_size': 11008, 'rotary_pct': 0.25,
        'num_attention_heads': 32, 'layer_norm_eps': 1e-5}
add('base', base)
add('activation-present', {**base, 'hidden_act': 'gelu'})
add('activation-empty', {**base, 'hidden_act': ''})
add('parallel-false', {**base, 'use_parallel_residual': False})
add('parallel-null', {**base, 'use_parallel_residual': None})
add('rotary-zero', {**base, 'rotary_pct': 0.0})
add('rotary-full', {**base, 'rotary_pct': 1.0})
add('zero-heads', {**base, 'num_attention_heads': 0})
for key in base:
    missing = dict(base)
    del missing[key]
    add(f'missing-{key}', missing)

rng = random.Random(0xB13726)
for seed in range(32):
    rng.seed(0xB13726 + seed)
    for index in range(40):
        heads = rng.choice([1, 2, 4, 8, 16, 32, 40, 64])
        hparams = {
            'max_position_embeddings': rng.choice([0, 1, 128, 2048, 4096, 32768]),
            'hidden_size': heads * rng.choice([16, 32, 64, 80, 96, 128]),
            'intermediate_size': rng.choice([128, 256, 1024, 4096, 11008, 14336]),
            'rotary_pct': rng.choice([0.0, 0.25, 0.5, 0.75, 1.0]),
            'num_attention_heads': heads,
            'layer_norm_eps': rng.choice([0.0, 1e-3, 1e-5, 1e-6]),
        }
        if rng.randrange(2): hparams['use_parallel_residual'] = rng.choice([True, False, None])
        if rng.randrange(2): hparams['hidden_act'] = rng.choice(['gelu', 'relu', '', None])
        add(f'random-{seed}-{index}', hparams, rng.randrange(0, 64))

out = Path(sys.argv[1])
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} GPTNeoX parameter cases from b13726 source')
