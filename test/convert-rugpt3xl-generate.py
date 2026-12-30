#!/usr/bin/env python3
"""Execute b13726 RuGPT3XLModel tensor fusion on generated event sequences.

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
             if isinstance(node, ast.ClassDef) and node.name == 'RuGPT3XLModel')
methods = [next(node for node in klass.body
                if isinstance(node, ast.FunctionDef) and node.name == name)
           for name in ('modify_tensors', 'prepare_tensors')]
for method in methods:
    for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
        arg.annotation = None
    method.returns = None
stub = ast.parse('''
class Tensor: pass
class ModelTensor:
    ATTN_QKV = 'ATTN_QKV'
class GGUF:
    MODEL_TENSOR = ModelTensor
gguf = GGUF()
class Logger:
    def debug(self, message): pass
logger = Logger()
class Torch:
    @staticmethod
    def cat(tensors, dim=0):
        if dim != 0: raise RuntimeError('only dim 0 is supported in this oracle')
        first = tensors[0].shape
        for tensor in tensors[1:]:
            if len(tensor.shape) != len(first):
                raise RuntimeError('Tensors must have same number of dimensions')
            if tensor.shape[1:] != first[1:]:
                raise RuntimeError('Sizes of tensors must match except in dimension 0')
        return FakeTensor(sum((tensor.data for tensor in tensors), []))
torch = Torch()
class TextModel:
    def __init__(self, block_count):
        self.block_count = block_count
    def format_tensor_name(self, tensor_type, bid, suffix=''):
        return f'blk.{bid}.attn_qkv{suffix}'
    def modify_tensors(self, data_torch, name, bid):
        yield (name, data_torch)
    def prepare_tensors(self): pass
class RuGPT3XLModel(TextModel):
    _qkv_parts = None
    pass
''')
stub.body[-1].body = [ast.Assign(
    targets=[ast.Name(id='_qkv_parts', ctx=ast.Store())], value=ast.Constant(None))] + methods

class FakeTensor:
    def __init__(self, data):
        self.data = data
        self.shape = shape_of(data)
    def tolist(self): return self.data

def shape_of(data):
    if not isinstance(data, list): return ()
    if not data: return (0,)
    return (len(data),) + shape_of(data[0])

scope = {'FakeTensor': FakeTensor}
exec(compile(ast.fix_missing_locations(stub), str(source), 'exec'), scope)

def execute(case):
    model = scope['RuGPT3XLModel'](case['block_count'])
    try:
        outputs = []
        for event in case['events']:
            data = FakeTensor(event['data'])
            outputs.extend(model.modify_tensors(data, event['name'], event['bid']))
        model.prepare_tensors()
        return {'outputs': [[name, data.tolist(), list(data.shape)]
                            for name, data in outputs]}
    except Exception as error:
        return {'error': f'{type(error).__name__}: {error}'}

def event(bid, part, suffix='weight', value=1):
    name = f'model.layers.{bid}.self_attn.{part}_proj.{suffix}'
    if suffix == 'bias': data = [value, value + 1]
    else: data = [[value, value + 1], [value + 2, value + 3]]
    return {'name': name, 'data': data, 'bid': bid}

cases = [
    {'label': 'weight-qkv-order-qkv', 'block_count': 1,
     'events': [event(0, 'q', value=1), event(0, 'k', value=5), event(0, 'v', value=9)]},
    {'label': 'weight-qkv-order-vqk', 'block_count': 1,
     'events': [event(0, 'v', value=9), event(0, 'q', value=1), event(0, 'k', value=5)]},
    {'label': 'bias-and-weight-independent', 'block_count': 1,
     'events': [event(0, 'q', value=1), event(0, 'q', 'bias', 10),
                event(0, 'k', 'bias', 20), event(0, 'v', 'bias', 30),
                event(0, 'k', value=5), event(0, 'v', value=9)]},
    {'label': 'interleaved-two-layers', 'block_count': 2,
     'events': [event(0, 'q'), event(1, 'q', value=10), event(0, 'k'),
                event(1, 'v', value=30), event(1, 'k', value=20), event(0, 'v')]},
    {'label': 'duplicate-q-overwrites', 'block_count': 1,
     'events': [event(0, 'q', value=1), event(0, 'q', value=40),
                event(0, 'k', value=5), event(0, 'v', value=9)]},
    {'label': 'incomplete-group', 'block_count': 1,
     'events': [event(0, 'q'), event(0, 'k')]},
    {'label': 'pass-through-name', 'block_count': 1,
     'events': [{'name': 'model.layers.0.input_layernorm.weight',
                 'data': [[1, 2], [3, 4]], 'bid': 0}]},
    {'label': 'missing-block-id', 'block_count': 1,
     'events': [{'name': 'model.layers.0.self_attn.q_proj.weight',
                 'data': [[1, 2]], 'bid': None}]},
    {'label': 'negative-block-index', 'block_count': 2,
     'events': [event(-1, 'q', value=1), event(-1, 'k', value=5),
                event(-1, 'v', value=9)]},
]

for seed in range(64):
    rng = random.Random(0xB13726 + seed)
    block_count = rng.randint(1, 4)
    events = []
    for bid in range(block_count):
        specs = {}
        parts = ['q', 'k', 'v']
        if rng.random() < 0.35:
            parts.pop(rng.randrange(len(parts)))
        if rng.random() < 0.2:
            parts += [rng.choice(['q', 'k', 'v'])]
        rng.shuffle(parts)
        for part in parts:
            suffix = rng.choice(['weight', 'bias'])
            if suffix not in specs:
                specs[suffix] = (rng.randint(1, 4), rng.randint(1, 3))
            length, width = specs[suffix]
            value = rng.randint(-30, 30)
            if suffix == 'weight':
                data = [[value + row * width + col for col in range(width)]
                        for row in range(length)]
            else:
                data = [value + offset for offset in range(length)]
            events.append({'name': f'model.layers.{bid}.self_attn.{part}_proj.{suffix}',
                           'data': data, 'bid': bid})
    cases.append({'label': f'random-{seed}', 'block_count': block_count,
                  'events': events})

for case in cases:
    case['expected'] = execute(case)
out = Path(sys.argv[1])
out.write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} RuGPT3XL fusion cases from b13726')
