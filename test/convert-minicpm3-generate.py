#!/usr/bin/env python3
"""Execute b13726 MiniCPM3Model.set_gguf_parameters on generated inputs.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/minicpm.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
model_class = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                   and n.name == 'MiniCPM3Model')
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
base = {'max_position_embeddings': 4096, 'hidden_size': 4096,
        'intermediate_size': 11008, 'num_attention_heads': 32,
        'num_key_value_heads': 8, 'rms_norm_eps': 1e-6, 'vocab_size': 64000,
        'q_lora_rank': 1536, 'kv_lora_rank': 512, 'qk_nope_head_dim': 128,
        'qk_rope_head_dim': 64}
def add(label, hparams, block_count, file_type):
    case = {'label': label, 'hparams': hparams, 'block_count': block_count,
            'file_type': file_type}
    case['expected'] = execute(case)
    cases.append(case)

add('base', dict(base), 61, 'MOSTLY_BF16')
add('no-query-lora', {k:v for k,v in base.items() if k != 'q_lora_rank'},
    32, 'MOSTLY_F16')
add('null-query-lora', {**base, 'q_lora_rank': None}, 1, 'ALL_F32')
add('zero-query-lora', {**base, 'q_lora_rank': 0}, 0, 'ALL_F32')
for key in base:
    h = dict(base); del h[key]
    add(f'missing-{key}', h, 2, 'MOSTLY_F16')

rng = random.Random(0xB13726)
for seed in range(32):
    rng.seed(0xB13726 + seed)
    for index in range(40):
        h = {'max_position_embeddings': rng.choice([0, 128, 2048, 4096, 8192]),
             'hidden_size': rng.choice([64, 128, 256, 512, 1024, 2048, 4096]),
             'intermediate_size': rng.choice([128, 512, 1024, 2048, 4096, 8192, 11008]),
             'num_attention_heads': rng.choice([1, 2, 4, 8, 12, 16, 32]),
             'num_key_value_heads': rng.choice([1, 2, 4, 8, 16]),
             'rms_norm_eps': rng.choice([0.0, 1e-3, 1e-5, 1e-6]),
             'vocab_size': rng.choice([32000, 50000, 64000, 128000]),
             'q_lora_rank': rng.choice([None, 0, 256, 512, 1536]),
             'kv_lora_rank': rng.choice([0, 128, 256, 512]),
             'qk_nope_head_dim': rng.choice([0, 64, 128, 192]),
             'qk_rope_head_dim': rng.choice([0, 32, 64, 128])}
        if rng.random() < 0.3: h.pop('q_lora_rank')
        if rng.random() < 0.15: h.pop(rng.choice(list(h)))
        add(f'random-{seed}-{index}', h, rng.randrange(0, 64),
            rng.choice(['ALL_F32', 'MOSTLY_F16', 'MOSTLY_BF16', 'MOSTLY_Q8_0']))

out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} MiniCPM3 parameter cases from b13726 source')
