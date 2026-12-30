#!/usr/bin/env python3
"""Execute b13726 GPTNeoXModel.modify_tensors on seeded tensor layouts.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import random
import re
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/gptneox.py')
tree = ast.parse(source.read_text(encoding='utf-8'))
klass = next(node for node in tree.body
             if isinstance(node, ast.ClassDef) and node.name == 'GPTNeoXModel')
method = next(node for node in klass.body
              if isinstance(node, ast.FunctionDef) and node.name == 'modify_tensors')
for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    arg.annotation = None
method.returns = None
stub = ast.parse('''
class TextModel:
    def modify_tensors(self, data, name, bid):
        yield (name, data)
class GPTNeoXModel(TextModel):
    pass
''')
stub.body[1].body = [method]

def reshape_list(flat, shape):
    if not shape: return flat[0]
    if len(shape) == 1: return flat[:shape[0]]
    width = 1
    for dim in shape[1:]: width *= dim
    return [reshape_list(flat[index * width:(index + 1) * width], shape[1:])
            for index in range(shape[0])]

def flatten(data):
    if isinstance(data, list):
        return [item for child in data for item in flatten(child)]
    return [data]

class FakeTensor:
    def __init__(self, data, shape=None):
        self.data = list(data) if shape is not None else flatten(data)
        self.shape = tuple(shape) if shape is not None else (len(self.data),)
    def reshape(self, shape):
        shape = list(shape)
        if -1 in shape:
            index = shape.index(-1)
            known = 1
            for dim in shape:
                if dim != -1: known *= dim
            shape[index] = len(self.data) // known
        total = 1
        for dim in shape: total *= dim
        if total != len(self.data):
            raise RuntimeError(f"shape '{shape}' is invalid for input of size {len(self.data)}")
        return FakeTensor(self.data, shape)
    def __getitem__(self, indices):
        if not isinstance(indices, tuple): indices = (indices,)
        indices = list(indices) + [slice(None)] * (len(self.shape) - len(indices))
        out_shape = [self.shape[axis] for axis, index in enumerate(indices)
                     if isinstance(index, slice)]
        total = 1
        for dim in out_shape: total *= dim
        values = []
        for flat_index in range(total):
            rem = flat_index
            out_index = [0] * len(out_shape)
            for axis in range(len(out_shape) - 1, -1, -1):
                out_index[axis] = rem % out_shape[axis]
                rem //= out_shape[axis]
            in_index = []
            out_axis = 0
            for index in indices:
                if isinstance(index, slice):
                    in_index.append(out_index[out_axis]); out_axis += 1
                else:
                    in_index.append(index)
            flat = 0
            for axis, index in enumerate(in_index):
                stride = 1
                for dim in self.shape[axis + 1:]: stride *= dim
                flat += index * stride
            values.append(self.data[flat])
        return FakeTensor(values, out_shape)
    def tolist(self): return reshape_list(self.data, self.shape)

class Torch:
    @staticmethod
    def cat(tensors, dim=0):
        shape = list(tensors[0].shape)
        shape[dim] = sum(tensor.shape[dim] for tensor in tensors)
        values = []
        for tensor in tensors: values.extend(tensor.data)
        return FakeTensor(values, shape)
torch = Torch()
class Logger:
    def info(self, message): pass
logger = Logger()
scope = {'re': re, 'torch': torch, 'logger': logger}
exec(compile(ast.fix_missing_locations(stub), str(source), 'exec'), scope)

def execute(case):
    model = scope['GPTNeoXModel']()
    model.hparams = case['hparams']
    try:
        outputs = list(model.modify_tensors(
            FakeTensor(case['data']), case['name'], case.get('bid')))
        return {'outputs': [[name, flatten(tensor.tolist())]
                            for name, tensor in outputs]}
    except Exception as error:
        return {'error': f'{type(error).__name__}: {error}'}

cases = [
    {'label': 'weight-head-interleave',
     'name': 'gpt_neox.layers.0.attention.query_key_value.weight',
     'hparams': {'hidden_size': 4, 'num_attention_heads': 2},
     'data': list(range(2 * 3 * 2 * 4)), 'bid': 0},
    {'label': 'bias-head-interleave',
     'name': 'gpt_neox.layers.3.attention.query_key_value.bias',
     'hparams': {'hidden_size': 6, 'num_attention_heads': 3},
     'data': list(range(18)), 'bid': 3},
    {'label': 'weight-uses-n-head-and-n-embed',
     'name': 'gpt_neox.layers.1.attention.query_key_value.weight.trailing',
     'hparams': {'n_head': 2, 'n_embed': 4},
     'data': list(range(2 * 3 * 2 * 4)), 'bid': 1},
    {'label': 'pass-through', 'name': 'gpt_neox.layers.0.input_layernorm.weight',
     'hparams': {'hidden_size': 8, 'num_attention_heads': 2},
     'data': [1, 2, 3], 'bid': 0},
    {'label': 'missing-head-assert',
     'name': 'gpt_neox.layers.0.attention.query_key_value.bias',
     'hparams': {'hidden_size': 4}, 'data': list(range(12)), 'bid': 0},
    {'label': 'missing-embed-assert',
     'name': 'gpt_neox.layers.0.attention.query_key_value.weight',
     'hparams': {'num_attention_heads': 2}, 'data': list(range(48)), 'bid': 0},
    {'label': 'explicit-null-head',
     'name': 'gpt_neox.layers.0.attention.query_key_value.bias',
     'hparams': {'n_head': None, 'num_attention_heads': 2, 'hidden_size': 4},
     'data': list(range(12)), 'bid': 0},
    {'label': 'explicit-null-embed',
     'name': 'gpt_neox.layers.0.attention.query_key_value.bias',
     'hparams': {'num_attention_heads': 2, 'hidden_size': None, 'n_embed': 4},
     'data': list(range(12)), 'bid': 0},
    {'label': 'invalid-weight-size',
     'name': 'gpt_neox.layers.0.attention.query_key_value.weight',
     'hparams': {'hidden_size': 4, 'num_attention_heads': 2},
     'data': list(range(47)), 'bid': 0},
    {'label': 'invalid-bias-size',
     'name': 'gpt_neox.layers.0.attention.query_key_value.bias',
     'hparams': {'hidden_size': 4, 'num_attention_heads': 2},
     'data': list(range(11)), 'bid': 0},
]

for seed in range(64):
    rng = random.Random(0xB13726 + seed)
    n_head = rng.randint(1, 4)
    head_dim = rng.randint(1, 5)
    hparams = {'hidden_size': n_head * head_dim,
               'num_attention_heads': n_head}
    if rng.random() < 0.5:
        hparams['n_head'] = n_head
        hparams['n_embed'] = n_head * head_dim
    weight = rng.choice([True, False])
    name = (f'gpt_neox.layers.{seed % 6}.attention.query_key_value.'
            f'{"weight" if weight else "bias"}')
    size = n_head * 3 * head_dim * (n_head * head_dim if weight else 1)
    data = [rng.randint(-500, 500) for _ in range(size)]
    cases.append({'label': f'random-{seed}', 'name': name, 'hparams': hparams,
                  'data': data, 'bid': seed % 6})

for case in cases:
    case['expected'] = execute(case)
out = Path(sys.argv[1])
out.write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} GPTNeoX layout cases from b13726')
