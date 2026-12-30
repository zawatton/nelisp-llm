#!/usr/bin/env python3
"""Execute b13726 GPT2Model.modify_tensors on generated tensor shapes.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/gpt2.py')
tree = ast.parse(source.read_text(encoding='utf-8'))
klass = next(node for node in tree.body
             if isinstance(node, ast.ClassDef) and node.name == 'GPT2Model')
method = next(node for node in klass.body
              if isinstance(node, ast.FunctionDef) and node.name == 'modify_tensors')
for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    arg.annotation = None
method.returns = None
stub = ast.parse('''
class TextModel:
    def map_tensor_name(self, name):
        return name
    def modify_tensors(self, data, name, bid):
        yield (name, data)
class GPT2Model(TextModel):
    pass
''')
stub.body[1].body = [method]

def shape_of(data):
    if not isinstance(data, list):
        return ()
    if not data:
        return (0,)
    return (len(data),) + shape_of(data[0])

def flatten(data):
    if isinstance(data, list):
        return [value for child in data for value in flatten(child)]
    return [data]

def reshape(flat, shape):
    if not shape:
        return flat[0]
    if len(shape) == 1:
        return flat[:shape[0]]
    width = 1
    for dim in shape[1:]:
        width *= dim
    return [reshape(flat[index * width:(index + 1) * width], shape[1:])
            for index in range(shape[0])]

class FakeTensor:
    def __init__(self, data):
        self.data = data
        self.shape = shape_of(data)
    def transpose(self, axis1, axis2):
        rank = len(self.shape)
        if axis1 >= rank or axis2 >= rank:
            raise IndexError(f'Dimension out of range (expected to be in range of '
                             f'[-{rank}, {rank - 1}], but got {max(axis1, axis2)})')
        axes = list(range(rank))
        axes[axis1], axes[axis2] = axes[axis2], axes[axis1]
        out_shape = tuple(self.shape[axis] for axis in axes)
        out = []
        size = 1
        for dim in out_shape:
            size *= dim
        for flat_index in range(size):
            rem = flat_index
            out_index = [0] * rank
            for axis in range(rank - 1, -1, -1):
                out_index[axis] = rem % out_shape[axis]
                rem //= out_shape[axis]
            in_index = [0] * rank
            for out_axis, in_axis in enumerate(axes):
                in_index[in_axis] = out_index[out_axis]
            value = self.data
            for index in in_index:
                value = value[index]
            out.append(value)
        return FakeTensor(reshape(out, out_shape))
    def tolist(self):
        return self.data

scope = {}
exec(compile(ast.fix_missing_locations(stub), str(source), 'exec'), scope)

def execute(case):
    model = scope['GPT2Model']()
    try:
        outputs = list(model.modify_tensors(FakeTensor(case['data']),
                                            case['name'], case['bid']))
        return {'outputs': [[name, tensor.tolist(), list(tensor.shape)]
                            for name, tensor in outputs]}
    except Exception as error:
        return {'error': f'{type(error).__name__}: {error}'}

cases = [
    {'label': 'drop-attn-bias', 'name': 'transformer.h.0.attn.bias',
     'data': [[1, 2], [3, 4]], 'bid': 0},
    {'label': 'drop-masked-bias', 'name': 'transformer.h.0.attn.masked_bias',
     'data': 1, 'bid': 0},
    {'label': 'transpose-c-attn', 'name': 'transformer.h.0.attn.c_attn.weight',
     'data': [[1, 2, 3], [4, 5, 6]], 'bid': 0},
    {'label': 'transpose-c-proj', 'name': 'transformer.h.0.attn.c_proj.weight',
     'data': [[[1, 2], [3, 4]], [[5, 6], [7, 8]]], 'bid': 0},
    {'label': 'transpose-c-fc', 'name': 'transformer.h.0.mlp.c_fc.weight',
     'data': [[1, 2], [3, 4], [5, 6]], 'bid': 0},
    {'label': 'keep-c-attn-bias', 'name': 'transformer.h.0.attn.c_attn.bias',
     'data': [1, 2, 3], 'bid': 0},
    {'label': 'keep-embedding-weight', 'name': 'transformer.wte.weight',
     'data': [[1, 2], [3, 4]], 'bid': None},
    {'label': 'rank-one-transpose-error', 'name': 'h.c_fc.weight',
     'data': [1, 2, 3], 'bid': 0},
]

for seed in range(24):
    rng = random.Random(0xB13726 + seed)
    names = ['h.attn.c_attn.weight', 'h.attn.c_proj.weight',
             'h.mlp.c_fc.weight', 'h.attn.c_attn.bias', 'h.other.weight',
             'h.attn.bias', 'h.attn.masked_bias']
    for index in range(32):
        name = rng.choice(names)
        rank = rng.choice([1, 2, 3, 4])
        shape = [rng.randint(1, 3) for _ in range(rank)]
        values = [rng.randint(-20, 20) for _ in range(__import__('math').prod(shape))]
        data = values
        for dim in reversed(shape[1:]):
            data = [data[offset:offset + dim]
                    for offset in range(0, len(data), dim)]
        if rank == 1:
            data = values
        cases.append({'label': f'random-{seed}-{index}', 'name': name,
                      'data': data, 'bid': rng.choice([None, index])})

for case in cases:
    case['expected'] = execute(case)
out = Path(sys.argv[1])
out.write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} GPT-2 tensor modification cases from b13726')
