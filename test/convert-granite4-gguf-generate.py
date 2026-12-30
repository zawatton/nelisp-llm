#!/usr/bin/env python3
"""Execute b13726 Granite4 vision metadata setup on generated configs.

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
methods = [next(node for node in klass.body
                if isinstance(node, ast.FunctionDef) and node.name == name)
           for name in ('get_normalized_projector_map', '__init__',
                        'set_gguf_parameters')]
for method in methods:
    for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
        arg.annotation = None
    method.returns = None
stub = ast.parse('''
class ModelBase:
    pass
class MmprojModel(ModelBase):
    def __init__(self, *args, **kwargs):
        self.global_config = kwargs['global_config']
    def set_gguf_parameters(self): pass
class VisionProjectorType:
    GRANITE4_VISION = 'GRANITE4_VISION'
class GGUF:
    VisionProjectorType = VisionProjectorType
gguf = GGUF()
class Granite4VisionMmprojModel(MmprojModel):
    pass
''')
stub.body[-1].body = methods

class Writer:
    def __init__(self): self.calls = []
    def __getattr__(self, name):
        def add(value): self.calls.append([name, value])
        return add

scope = {'Writer': Writer}
exec(compile(ast.fix_missing_locations(stub), str(source), 'exec'), scope)

def execute(case):
    model = scope['Granite4VisionMmprojModel'](global_config=case['config'])
    model.hparams = case['hparams']
    model.hparams_vision = {}
    model.gguf_writer = Writer()
    try:
        model.set_gguf_parameters()
        return {'operations': model.gguf_writer.calls}
    except Exception as error:
        return {'error': f'{type(error).__name__}: {error}'}

def config(text_layers, vision_layers, rate='8/2', deepstack=None,
           spatial=None, pinpoints=None):
    value = {'text_config': {'num_hidden_layers': text_layers},
             'vision_config': {'num_hidden_layers': vision_layers},
             'downsample_rate': rate}
    if deepstack is not None: value['deepstack_layer_map'] = deepstack
    if spatial is not None: value['spatial_target_layers'] = spatial
    if pinpoints is not None: value['image_grid_pinpoints'] = pinpoints
    return value

cases = [
    {'label': 'defaults-empty-map', 'config': config(8, 6), 'hparams': {}},
    {'label': 'custom-image-and-eps',
     'config': config(12, 8, '4/2', [[1, 3]], [5], [[384, 384], [512, 768]]),
     'hparams': {'layer_norm_eps': 1e-5, 'image_size': 448}},
    {'label': 'no-spatial-pins',
     'config': config(3, 2, '1/1', [[0, 1], [1, 2]]), 'hparams': {}},
    {'label': 'bad-rate-parts', 'config': config(4, 4, '8/2/1'), 'hparams': {}},
    {'label': 'bad-rate-int', 'config': config(4, 4, 'x/2'), 'hparams': {}},
    {'label': 'missing-rate', 'config': {'text_config': {'num_hidden_layers': 4},
                                        'vision_config': {'num_hidden_layers': 4}},
     'hparams': {}},
]

for seed in range(64):
    rng = random.Random(0xB13726 + seed)
    text_layers = rng.randint(1, 24)
    vision_layers = rng.randint(1, 20)
    deepstack = [[rng.randrange(vision_layers), rng.randrange(text_layers)]
                 for _ in range(rng.randint(0, 8))]
    spatial = [rng.randrange(text_layers) for _ in range(rng.randint(0, 8))]
    pins = ([[rng.choice([224, 384, 512, 768]), rng.choice([224, 384, 512, 768])]
             for _ in range(rng.randint(0, 4))])
    case = {'label': f'random-{seed}',
            'config': config(text_layers, vision_layers,
                             rng.choice(['1/1', '2/1', '4/2', '8/2']),
                             deepstack, spatial, pins),
            'hparams': {'layer_norm_eps': rng.choice([1e-6, 1e-5, 1e-4]),
                        'image_size': rng.choice([224, 384, 448, 512])}}
    cases.append(case)

for case in cases:
    case['expected'] = execute(case)
out = Path(sys.argv[1])
out.write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} Granite4 vision metadata cases from b13726')
