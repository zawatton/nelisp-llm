#!/usr/bin/env python3
"""Execute b13726 Granite4VisionMmprojModel.modify_tensors names.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import random
import re
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/granite.py')
tree = ast.parse(source.read_text(encoding='utf-8'))
klass = next(node for node in tree.body
             if isinstance(node, ast.ClassDef) and node.name == 'Granite4VisionMmprojModel')
method = next(node for node in klass.body
              if isinstance(node, ast.FunctionDef) and node.name == 'modify_tensors')
for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    arg.annotation = None
method.returns = None
stub = ast.parse('''
class MmprojModel:
    def modify_tensors(self, data, name, bid):
        yield (name, data, bid)
class Granite4VisionMmprojModel(MmprojModel):
    pass
''')
stub.body[1].body = [method]
scope = {'re': re}
exec(compile(ast.fix_missing_locations(stub), str(source), 'exec'), scope)

def execute(case):
    model = scope['Granite4VisionMmprojModel']()
    model._tensor_prefix_map = dict(case['prefix_map'])
    try:
        outputs = list(model.modify_tensors(case['data'], case['name'], case['bid']))
        return {'outputs': [[name, data, bid] for name, data, bid in outputs]}
    except Exception as error:
        return {'error': f'{type(error).__name__}: {error}'}

cases = [
    {'label': 'two-ids', 'prefix_map': [['model.layerwise_projectors.0', 2]],
     'name': 'model.layerwise_projectors.0.layer.0.attn.q_proj.weight',
     'data': [1, 2], 'bid': None},
    {'label': 'one-id', 'prefix_map': [['model.spatial_projectors.1', 3]],
     'name': 'model.spatial_projectors.1.weight', 'data': [3], 'bid': None},
    {'label': 'no-prefix', 'prefix_map': [['model.spatial_projectors.1', 3]],
     'name': 'model.layers.0.weight', 'data': [4], 'bid': 0},
    {'label': 'matched-no-id', 'prefix_map': [['model.layerwise_projectors.0', 1]],
     'name': 'model.layerwise_projectors.0', 'data': [5], 'bid': None},
    {'label': 'matched-three-ids', 'prefix_map': [['model.layerwise_projectors.0', 1]],
     'name': 'model.layerwise_projectors.0.layer.0.block.2.weight',
     'data': [6], 'bid': None},
    {'label': 'first-prefix-wins',
     'prefix_map': [['model.layerwise', 7], ['model.layerwise_projectors.0', 2]],
     'name': 'model.layerwise_projectors.0.layer.0.weight', 'data': [7], 'bid': None},
]

for seed in range(64):
    rng = random.Random(0xB13726 + seed)
    typ = rng.choice(['layerwise', 'spatial'])
    type_idx = rng.randint(0, 4)
    projector_idx = rng.randint(0, 8)
    prefix = f'model.{typ}_projectors.{type_idx}'
    count = rng.choice([1, 2])
    middle = '.'.join(f'stage.{rng.randint(0, 9)}' for _ in range(count))
    suffix = rng.choice(['weight', 'bias', 'scale'])
    name = f'{prefix}.{middle}.{suffix}'
    prefix_map = [[prefix, projector_idx]]
    if rng.random() < 0.25:
        prefix_map = [[f'model.other_projectors.{type_idx}', projector_idx]]
    cases.append({'label': f'random-{seed}', 'prefix_map': prefix_map,
                  'name': name, 'data': [rng.randint(-20, 20) for _ in range(4)],
                  'bid': rng.choice([None, 0, 1])})

for case in cases:
    case['expected'] = execute(case)
out = Path(sys.argv[1])
out.write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} Granite4 tensor-name cases from b13726')
