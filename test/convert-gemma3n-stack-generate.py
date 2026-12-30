#!/usr/bin/env python3
"""Execute b13726 Gemma3NModel._stack_matrices on varied tensor shapes.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import itertools
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/gemma.py')
tree = ast.parse(source.read_text(encoding='utf-8'))
gemma3n = next(n for n in tree.body if isinstance(n, ast.ClassDef)
               and n.name == 'Gemma3NModel')
method = next(n for n in gemma3n.body if isinstance(n, ast.FunctionDef)
              and n.name == '_stack_matrices')
method.decorator_list = []
for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    arg.annotation = None
method.returns = None
node = ast.ClassDef(name='Gemma3NModel', bases=[], keywords=[], body=[method], decorator_list=[])

class Tensor:
    def __init__(self, shape, data): self.shape, self.data = shape, data
    def numel(self): return __import__('math').prod(self.shape)

class Torch:
    @staticmethod
    def stack(matrices, dim=0):
        if not matrices: raise RuntimeError('stack expects a non-empty TensorList')
        shape = matrices[0].shape
        for index, tensor in enumerate(matrices[1:], 1):
            if tensor.shape != shape:
                raise RuntimeError(f'stack expects each tensor to be equal size, but got {list(shape)} at entry 0 and {list(tensor.shape)} at entry {index}')
        if dim != 0: raise RuntimeError('test oracle only uses dim=0')
        return Tensor((len(matrices), *shape), [tensor.data for tensor in matrices])

scope = {'torch': Torch}
exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])),
             str(source), 'exec'), scope)

def execute(cases):
    matrices = [Tensor(tuple(row['shape']), row['data']) for row in cases]
    try:
        out = scope['Gemma3NModel']()._stack_matrices(matrices)
    except Exception as error:
        return {'error': f'{type(error).__name__}: {error}'}
    if out is None: return {'none': True}
    return {'shape': list(out.shape), 'data': out.data}

cases = [{'label': 'empty-list', 'matrices': []},
         {'label': 'zero-first', 'matrices': [{'shape': [0, 2], 'data': []},
                                               {'shape': [3], 'data': [1, 2, 3]}]},
         {'label': 'zero-later', 'matrices': [{'shape': [2], 'data': [1, 2]},
                                               {'shape': [2, 0], 'data': [[], []]}]},
         {'label': 'scalar', 'matrices': [{'shape': [], 'data': 7}]},
         {'label': 'shape-mismatch', 'matrices': [{'shape': [2], 'data': [1, 2]},
                                                   {'shape': [3], 'data': [1, 2, 3]}]}]
shapes = [[], [1], [2], [3], [1, 2], [2, 1], [2, 3], [1, 1, 2], [0], [0, 2]]
for seed in range(64):
    rng = random.Random(0xB13726 + seed)
    for index in range(16):
        count = rng.randrange(1, 6)
        first = rng.choice(shapes)
        rows = []
        for matrix in range(count):
            shape = first if rng.random() < .82 else rng.choice(shapes)
            size = __import__('math').prod(shape)
            values = [rng.randrange(-20, 21) for _ in range(size)]
            # Flat data is sufficient for the stacking behavior under test.
            rows.append({'shape': shape, 'data': values if shape else values[0]})
        cases.append({'label': f'random-{seed}-{index}', 'matrices': rows})
for case in cases:
    case['expected'] = execute(case['matrices'])
Path(sys.argv[1]).write_text(json.dumps(cases), encoding='utf-8')
print(f'generated {len(cases)} Gemma3n matrix-stack cases from b13726 source')
