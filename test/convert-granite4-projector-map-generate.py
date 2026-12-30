#!/usr/bin/env python3
"""Execute b13726 Granite4 projector-map normalization on generated configs.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/granite.py')
tree = ast.parse(source.read_text(encoding='utf-8'))
klass = next(node for node in tree.body
             if isinstance(node, ast.ClassDef) and node.name == 'Granite4VisionMmprojModel')
method = next(node for node in klass.body
              if isinstance(node, ast.FunctionDef)
              and node.name == 'get_normalized_projector_map')
init_method = next(node for node in klass.body
                   if isinstance(node, ast.FunctionDef) and node.name == '__init__')
for found in (method, init_method):
    for arg in (*found.args.posonlyargs, *found.args.args, *found.args.kwonlyargs):
        arg.annotation = None
    found.returns = None
stub = ast.parse('''
class MmprojModel:
    def __init__(self, *args, **kwargs):
        self.global_config = kwargs['global_config']
class Granite4VisionMmprojModel(MmprojModel):
    pass
''')
stub.body[1].body = [method, init_method]
scope = {}
exec(compile(ast.fix_missing_locations(stub), str(source), 'exec'), scope)

def execute(config):
    try:
        model = scope['Granite4VisionMmprojModel'](global_config=config)
        values = model.get_normalized_projector_map(config)
        return {'map': values,
                'n_proj': model._n_proj,
                'tensor_prefix_map': model._tensor_prefix_map,
                'vision_feature_layers': model._vision_feature_layers,
                'spatial_offsets': model._spatial_offsets}
    except Exception as error:
        return {'error': f'{type(error).__name__}: {error}'}

def config(text_layers, vision_layers, deepstack=None, spatial=None,
           spatial_vision=None):
    value = {'text_config': {'num_hidden_layers': text_layers},
             'vision_config': {'num_hidden_layers': vision_layers}}
    if deepstack is not None: value['deepstack_layer_map'] = deepstack
    if spatial is not None: value['spatial_target_layers'] = spatial
    if spatial_vision is not None: value['spatial_vision_layer'] = spatial_vision
    return value

cases = [
    {'label': 'empty', 'config': config(8, 6)},
    {'label': 'deepstack-sorted', 'config': config(8, 6, [[5, 3], [0, 7], [2, 1]])},
    {'label': 'negative-indices', 'config': config(8, 6, [[-1, -1], [-3, -4]], [7, 0], -2)},
    {'label': 'spatial-only', 'config': config(16, 12, spatial=[1, 4, 9])},
    {'label': 'ties-stable', 'config': config(8, 6, [[2, 3], [4, 3]], [3], 5)},
    {'label': 'explicit-null-maps', 'config': config(8, 6, None, None)},
]

for seed in range(64):
    rng = random.Random(0xB13726 + seed)
    text_layers = rng.randint(1, 32)
    vision_layers = rng.randint(1, 24)
    deepstack = [[rng.randint(-vision_layers, vision_layers - 1),
                  rng.randint(-text_layers, text_layers - 1)]
                 for _ in range(rng.randint(0, 12))]
    spatial = [rng.randint(-text_layers, text_layers - 1)
               for _ in range(rng.randint(0, 12))]
    spatial_vision = rng.randint(-vision_layers, vision_layers - 1)
    cases.append({'label': f'random-{seed}',
                  'config': config(text_layers, vision_layers, deepstack,
                                   spatial, spatial_vision)})

for case in cases:
    case['expected'] = execute(case['config'])
out = Path(sys.argv[1])
out.write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} Granite4 projector-map cases from b13726')
