#!/usr/bin/env python3
"""Execute b13726 OrionModel.set_gguf_parameters on generated hparams.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/orion.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
model_class = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                   and n.name == 'OrionModel')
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
    model.ftype = case['file_type']
    model.gguf_writer = Writer()
    try:
        model.set_gguf_parameters()
    except Exception as exc:
        return {'error': f'{type(exc).__name__}: {exc}'}
    return {'operations': model.gguf_writer.calls}

cases = []
def add(label, hparams, block_count=40, file_type='MOSTLY_F16'):
    case = {'label': label, 'hparams': hparams,
            'block_count': block_count, 'file_type': file_type}
    case['expected'] = execute(case)
    cases.append(case)

base = {'num_attention_heads': 40, 'hidden_size': 5120,
        'intermediate_size': 13824, 'rms_norm_eps': 1e-5}
add('sequence-length-key', {**base, 'max_sequence_length': 8192})
add('position-embeddings-key', {**base, 'max_position_embeddings': 4096})
add('model-max-length-key', {**base, 'model_max_length': 2048})
add('all-context-keys-priority', {**base, 'max_sequence_length': 512,
                                  'max_position_embeddings': 1024, 'model_max_length': 2048})
add('default-kv-heads', {**base, 'max_sequence_length': 1})
add('explicit-kv-heads', {**base, 'max_sequence_length': 77,
                          'num_key_value_heads': 8})
add('explicit-null-kv-heads', {**base, 'max_sequence_length': 32,
                               'num_key_value_heads': None})
add('missing-context', dict(base))
missing_attention = dict(base)
missing_attention.pop('num_attention_heads')
missing_attention['max_sequence_length'] = 128
add('missing-attention-heads', missing_attention)
add('negative-context-is-preserved', {**base, 'max_sequence_length': -7})

rng = random.Random(0xB13726)
context_keys = ['max_sequence_length', 'max_position_embeddings', 'model_max_length']
for seed in range(32):
    rng.seed(0xB13726 + seed)
    for index in range(40):
        hparams = {'num_attention_heads': rng.choice([1, 2, 4, 8, 16, 32, 40]),
                   'hidden_size': rng.choice([64, 128, 512, 1024, 2048, 5120]),
                   'intermediate_size': rng.choice([128, 256, 2048, 4096, 13824]),
                   'rms_norm_eps': rng.choice([1e-3, 1e-5, 1e-6, 0.0])}
        for key in context_keys:
            if rng.randrange(2): hparams[key] = rng.choice([0, 1, 128, 2048, 8192])
        if rng.randrange(2): hparams['num_key_value_heads'] = rng.choice([None, 1, 2, 4, 8, 40])
        add(f'random-{seed}-{index}', hparams,
            rng.randrange(0, 80), rng.choice(['ALL_F32', 'MOSTLY_F16', 'MOSTLY_BF16']))

out = Path(sys.argv[1])
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} Orion parameter cases from b13726 source')
