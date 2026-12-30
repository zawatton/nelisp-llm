#!/usr/bin/env python3
"""Execute b13726 T5 parameter setters over generated inputs.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import logging
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/t5.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
classes = {}
for name in ('T5Model', 'T5EncoderModel'):
    model_class = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
    method = next(n for n in model_class.body if isinstance(n, ast.FunctionDef)
                  and n.name == 'set_gguf_parameters')
    method.decorator_list = []
    for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
        arg.annotation = None
    method.returns = None
    classes[name] = method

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

def execute(case):
    model = Reference()
    model.hparams = case['hparams']
    model.block_count = case['block_count']
    model.ftype = case['file_type']
    model.gguf_writer = Writer()
    method = classes[case['model']]
    scope = {'logger': logging.getLogger('t5-reference-oracle')}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
                 str(source), 'exec'), scope)
    model.set_gguf_parameters = scope['set_gguf_parameters'].__get__(model, Reference)
    try: model.set_gguf_parameters()
    except Exception as exc: return {'error': f'{type(exc).__name__}: {exc}'}
    return {'operations': model.gguf_writer.calls}

cases = []
base = {'n_positions': 512, 'd_model': 768, 'd_ff': 2048, 'num_heads': 12,
        'd_kv': 64, 'layer_norm_epsilon': 1e-6,
        'relative_attention_num_buckets': 32, 'decoder_start_token_id': 0}
def add(label, model_name, hparams, block_count, file_type):
    case = {'label': label, 'model': model_name, 'hparams': hparams,
            'block_count': block_count, 'file_type': file_type}
    case['expected'] = execute(case)
    cases.append(case)

for model_name in classes:
    add('base', model_name, dict(base), 12, 'MOSTLY_F16')
    add('default-context', model_name, {k:v for k,v in base.items() if k != 'n_positions'},
        24, 'MOSTLY_BF16')
    add('null-context-zero-decoder-count', model_name,
        {**base, 'n_positions': None, 'num_decoder_layers': 0}, 0, 'ALL_F32')
    for key in ('d_model', 'd_ff', 'num_heads', 'd_kv', 'layer_norm_epsilon',
                'relative_attention_num_buckets'):
        h = dict(base); del h[key]
        add(f'missing-{key}', model_name, h, 2, 'MOSTLY_F16')
    if model_name == 'T5Model':
        h = dict(base); del h['decoder_start_token_id']
        add('missing-decoder-start', model_name, h, 2, 'MOSTLY_F16')

rng = random.Random(0xB13726)
for seed in range(32):
    rng.seed(0xB13726 + seed)
    for index in range(40):
        h = {'n_positions': rng.choice([None, 0, 64, 128, 512, 1024, 2048]),
             'd_model': rng.choice([8, 16, 32, 64, 128, 256, 512, 768, 1024]),
             'd_ff': rng.choice([32, 64, 128, 512, 1024, 2048, 4096]),
             'num_heads': rng.choice([1, 2, 4, 8, 12, 16, 32]),
             'd_kv': rng.choice([8, 16, 32, 64, 128]),
             'layer_norm_epsilon': rng.choice([1e-3, 1e-5, 1e-6, 0.0]),
             'relative_attention_num_buckets': rng.choice([0, 8, 16, 32, 64]),
             'decoder_start_token_id': rng.choice([0, 1, 2, 99]),
             'num_decoder_layers': rng.choice([None, 0, 1, 6, 12, 24])}
        if rng.random() < 0.4: h.pop('num_decoder_layers')
        add(f'random-{seed}-{index}', rng.choice(list(classes)), h,
            rng.randrange(0, 64), rng.choice(['ALL_F32', 'MOSTLY_F16', 'MOSTLY_BF16']))

out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} T5 parameter cases from b13726 source')
