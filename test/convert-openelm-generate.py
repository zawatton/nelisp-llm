#!/usr/bin/env python3
"""Execute b13726 OpenELMModel.set_gguf_parameters on generated inputs.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/openelm.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
model_class = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                   and n.name == 'OpenELMModel')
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
    model._n_embd = case['n_embedding']
    model._num_kv_heads = case['kv_heads']
    model._num_query_heads = case['query_heads']
    model._ffn_dims = case['feed_forward']
    model.ftype = case['file_type']
    model.gguf_writer = Writer()
    try: model.set_gguf_parameters()
    except Exception as exc: return {'error': f'{type(exc).__name__}: {exc}'}
    return {'operations': model.gguf_writer.calls}

cases = []
def add(label, hparams, count, n_embedding, kv, query, ff, file_type):
    case = {'label': label, 'hparams': hparams, 'block_count': count,
            'n_embedding': n_embedding, 'kv_heads': kv, 'query_heads': query,
            'feed_forward': ff, 'file_type': file_type}
    case['expected'] = execute(case)
    cases.append(case)

base = {'head_dim': 64, 'max_context_length': 2048, 'rope_freq_constant': 10000.0}
add('base', dict(base), 3, 768, [2, 2, 2], [12, 12, 12], [1024, 1024, 1536], 'MOSTLY_F16')
add('empty-layers', {**base, 'head_dim': 32}, 0, 128, [], [], [], 'ALL_F32')
add('missing-head', {'max_context_length': 2048, 'rope_freq_constant': 10000.0},
    1, 256, [1], [4], [512], 'MOSTLY_F16')
add('missing-context', {'head_dim': 64, 'rope_freq_constant': 10000.0},
    1, 256, [1], [4], [512], 'MOSTLY_F16')
add('missing-rope-base', {'head_dim': 64, 'max_context_length': 2048},
    1, 256, [1], [4], [512], 'MOSTLY_F16')
add('bad-kv-length', dict(base), 2, 128, [1], [4, 4], [512, 512], 'MOSTLY_F16')
add('bad-query-length', dict(base), 2, 128, [1, 1], [4], [512, 512], 'MOSTLY_F16')
add('bad-ff-length', dict(base), 2, 128, [1, 1], [4, 4], [512], 'MOSTLY_F16')

rng = random.Random(0xB13726)
for seed in range(32):
    rng.seed(0xB13726 + seed)
    for index in range(40):
        count = rng.randrange(0, 25)
        h = {'head_dim': rng.choice([16, 32, 64, 128]),
             'max_context_length': rng.choice([128, 512, 2048, 8192, 32768]),
             'rope_freq_constant': rng.choice([10000.0, 500000.0, 1000000.0])}
        kv = [rng.choice([1, 2, 4, 8, 16]) for _ in range(count)]
        query = [rng.choice([1, 2, 4, 8, 12, 16, 32]) for _ in range(count)]
        ff = [rng.choice([128, 256, 512, 1024, 2048, 4096]) for _ in range(count)]
        if rng.random() < 0.12: kv = kv[:-1]
        if rng.random() < 0.12: query = query[:-1]
        if rng.random() < 0.12: ff = ff[:-1]
        add(f'random-{seed}-{index}', h, count, rng.choice([128, 256, 768, 1024]),
            kv, query, ff, rng.choice(['ALL_F32', 'MOSTLY_F16', 'MOSTLY_BF16']))

out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} OpenELM parameter cases from b13726 source')
