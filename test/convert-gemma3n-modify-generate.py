#!/usr/bin/env python3
"""Execute b13726 Gemma3NModel.modify_tensors with tensor stubs.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/gemma.py')
tree = ast.parse(source.read_text(encoding='utf-8'))
classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
child = classes['Gemma3NModel']
parent = classes['Gemma3Model']
def get_method(cls, name):
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
    fn.decorator_list = []
    for arg in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs):
        arg.annotation = None
    fn.returns = None
    return fn
modify = get_method(child, 'modify_tensors')
stack = get_method(child, '_stack_matrices')

class Tensor:
    def __init__(self, shape, data):
        self.shape, self.data = tuple(shape), data
        self.dtype, self.device = 'float32', 'cpu'
    def numel(self):
        n = 1
        for d in self.shape: n *= d
        return n
    def to(self, **_kwargs): return self

class Writer: pass
class Torch:
    @staticmethod
    def zeros(shape, **_kwargs):
        rows, width = shape
        return Tensor(shape, [[0 for _ in range(width)] for _ in range(rows)])
    @staticmethod
    def cat(tensors, dim=0):
        if dim != 0: raise RuntimeError('oracle only supports dim=0')
        shape = list(tensors[0].shape)
        shape[0] = sum(t.shape[0] for t in tensors)
        return Tensor(shape, sum((t.data for t in tensors), []))
    @staticmethod
    def stack(tensors, dim=0):
        if not tensors: raise RuntimeError('stack expects a non-empty TensorList')
        shape = tensors[0].shape
        for index, tensor in enumerate(tensors[1:], 1):
            if tensor.shape != shape:
                raise RuntimeError(f'stack expects each tensor to be equal size, but got {list(shape)} at entry 0 and {list(tensor.shape)} at entry {index}')
        if dim != 0: raise RuntimeError('oracle only supports dim=0')
        return Tensor((len(tensors), *shape), [t.data for t in tensors])

stubs = ast.parse('''
class ModelBase:
    def modify_tensors(self, data_torch, name, bid):
        yield name, data_torch
class Gemma3Model(ModelBase):
    def modify_tensors(self, data_torch, name, bid):
        yield from ModelBase.modify_tensors(self, data_torch, name, bid)
class Gemma3NModel(Gemma3Model):
    pass
''')
stubs.body[-1].body = [stack, modify]
scope = {'torch': Torch, 'ModelBase': stubs.body[0],
         'logger': type('Logger', (), {'info': staticmethod(lambda *_: None)})}
exec(compile(ast.fix_missing_locations(stubs), str(source), 'exec'), scope)

def execute(case):
    model = scope['Gemma3NModel']()
    model._altup_proj = [Tensor((0,), []) for _ in range(3)]
    model._altup_unembd = [Tensor((0,), []) for _ in range(3)]
    model.hparams = case['hparams']
    model.gguf_writer = Writer()
    outputs = []
    for step in case['steps']:
        tensor = Tensor(step['shape'], step['data'])
        try:
            produced = list(model.modify_tensors(tensor, step['name'], None))
        except Exception as error:
            return {'error': f'{type(error).__name__}: {error}', 'outputs': outputs}
        outputs.append([[name, list(value.shape), value.data] for name, value in produced])
    return {'outputs': outputs}

cases = []
cases.append({'label': 'pad-short-token-embeddings', 'hparams': {'vocab_size': 4},
              'steps': [{'name': 'model.embed_tokens.weight', 'shape': [2, 2], 'data': [[1, 2], [3, 4]]}]})
cases.append({'label': 'pad-per-layer', 'hparams': {'vocab_size': 5},
              'steps': [{'name': 'model.embed_tokens_per_layer.weight', 'shape': [1, 3], 'data': [[6, 7, 8]]}]})
cases.append({'label': 'no-pad-larger', 'hparams': {'vocab_size': 2},
              'steps': [{'name': 'model.embed_tokens.weight', 'shape': [3, 1], 'data': [[1], [2], [3]]}]})
for branch, canonical in [('altup_projections', 'model.altup_projections.weight'),
                          ('altup_unembed_projections', 'model.altup_unembed_projections.weight')]:
    for order in ([0, 1, 2], [2, 0, 1], [1, 2, 0]):
        cases.append({'label': f'{branch}-{order}', 'hparams': {}, 'steps': [
            {'name': f'model.{branch}.{i}.weight', 'shape': [2, 2],
             'data': [[i, 1], [2, i]]} for i in order]})
cases.append({'label': 'zero-altup-delays-output', 'hparams': {}, 'steps': [
    {'name': f'model.altup_projections.{i}.weight', 'shape': [2, 2], 'data': [[i, 0], [0, i]]}
    for i in (0, 1)] + [{'name': 'model.altup_projections.2.weight', 'shape': [0, 2], 'data': []}]})
cases.append({'label': 'altup-unequal-shapes', 'hparams': {}, 'steps': [
    {'name': 'model.altup_projections.0.weight', 'shape': [2, 2], 'data': [[0, 0], [0, 0]]},
    {'name': 'model.altup_projections.1.weight', 'shape': [3, 1], 'data': [[0], [0], [0]]},
    {'name': 'model.altup_projections.2.weight', 'shape': [2, 2], 'data': [[0, 0], [0, 0]]}]})
cases.append({'label': 'unknown-altup-index', 'hparams': {}, 'steps': [
    {'name': 'model.altup_projections.3.weight', 'shape': [1, 1], 'data': [[9]]}]})
for seed in range(64):
    rng = random.Random(0xB13726 + seed)
    for index in range(16):
        base = ['attention.q_proj.weight', 'model.norm.weight',
                'model.embed_tokens.weight', 'model.embed_tokens_per_layer.weight']
        steps = []
        for _ in range(rng.randrange(1, 7)):
            kind = rng.choice(base + ['altup_projections', 'altup_unembed_projections'])
            if kind in ('altup_projections', 'altup_unembed_projections'):
                name = f'model.{kind}.{rng.randrange(3)}.weight'
                shape = rng.choice([[0, 2], [1, 1], [2, 2], [3, 1]])
            else:
                name = kind
                shape = [rng.randrange(1, 4), rng.randrange(1, 4)]
            data = [[rng.randrange(-9, 10) for _ in range(shape[1])]
                    for _ in range(shape[0])]
            steps.append({'name': name, 'shape': shape, 'data': data})
        cases.append({'label': f'random-{seed}-{index}',
                      'hparams': {'vocab_size': rng.randrange(2, 7)}, 'steps': steps})
for case in cases: case['expected'] = execute(case)
Path(sys.argv[1]).write_text(json.dumps(cases), encoding='utf-8')
print(f'generated {len(cases)} Gemma3n modify cases from b13726 source')
