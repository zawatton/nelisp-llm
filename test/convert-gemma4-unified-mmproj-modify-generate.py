#!/usr/bin/env python3
"""Execute b13726 Unified multimodal tensor transformations.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

import numpy as np

source = Path('/tmp/llama-ref/src/conversion/gemma.py')
tree = ast.parse(source.read_text(encoding='utf-8'))
vision = next(node for node in tree.body
              if isinstance(node, ast.ClassDef) and node.name == 'Gemma4VisionAudioModel')
unified = next(node for node in tree.body
               if isinstance(node, ast.ClassDef) and node.name == 'Gemma4UnifiedVisionAudioModel')
methods = []
for klass, name in [(vision, 'is_audio_tensor'), (vision, 'modify_tensors'),
                    (unified, 'modify_tensors')]:
    method = next(node for node in klass.body
                  if isinstance(node, ast.FunctionDef) and node.name == name)
    for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
        arg.annotation = None
    method.returns = None
    methods.append(method)
stub = ast.parse('''
class MmprojModel:
    def map_tensor_name(self, name, try_suffixes):
        return name
class Gemma4VisionAudioModel(MmprojModel):
    pass
class Gemma4UnifiedVisionAudioModel(Gemma4VisionAudioModel):
    pass
''')
stub.body[1].body = methods[:2]
stub.body[2].body = methods[2:]

class FakeTensor:
    def __init__(self, data): self.data = np.asarray(data, dtype=np.float32)
    @property
    def shape(self): return self.data.shape
    def unsqueeze(self, axis): return FakeTensor(np.expand_dims(self.data, axis))
    def reshape(self, *dims): return FakeTensor(self.data.reshape(*dims))
    def permute(self, *axes): return FakeTensor(np.transpose(self.data, axes))
    def contiguous(self): return FakeTensor(np.ascontiguousarray(self.data))
    def tolist(self): return self.data.tolist()
    def __getitem__(self, key): return FakeTensor(self.data[key])

class Functional:
    @staticmethod
    def softplus(tensor):
        result = np.logaddexp(np.float32(0.0), tensor.data)
        result = np.where(tensor.data > 20.0, tensor.data, result)
        return FakeTensor(result)
class NN: functional = Functional
class Torch:
    nn = NN
    @staticmethod
    def tensor(data, dtype=None): return FakeTensor(data)
    @staticmethod
    def arange(n): return np.arange(n)

scope = {'torch': Torch()}
exec(compile(ast.fix_missing_locations(stub), str(source), 'exec'), scope)

def execute(case):
    model = scope['Gemma4UnifiedVisionAudioModel']()
    model.hparams_vision = case['vision_hparams']
    model.hparams_audio = {}
    tensor = FakeTensor(case['data'])
    try:
        outputs = list(model.modify_tensors(tensor, case['name'], case['bid']))
        return {'outputs': [[name, data.tolist(), list(data.shape)] for name, data in outputs]}
    except Exception as error:
        return {'error': f'{type(error).__name__}: {error}'}

cases = [
    {'label': 'pos-embedding', 'name': 'tower.pos_embedding',
     'data': [[[float(x + 10*y + 100*z) for z in range(4)] for y in range(3)] for x in range(2)],
     'vision_hparams': {}, 'bid': None},
    {'label': 'pos-norm', 'name': 'model.vision_tower.encoder.blocks.0.pos_norm.weight',
     'data': [[1.0, 2.0]], 'vision_hparams': {}, 'bid': 0},
    {'label': 'patch-dense-p2', 'name': 'model.vision_tower.encoder.patch_dense.weight',
     'data': [[float(x) for x in range(12)], [float(x + 12) for x in range(12)]],
     'vision_hparams': {'model_patch_size': 2}, 'bid': None},
    {'label': 'patch-dense-fallback', 'name': 'model.vision_tower.encoder.patch_dense.weight',
     'data': [[float(x) for x in range(12)]],
     'vision_hparams': {'patch_size': 1, 'pooling_kernel_size': 2}, 'bid': None},
    {'label': 'patch-ln1-weight', 'name': 'model.vision_tower.encoder.patch_ln1.weight',
     'data': [[float(x), float(x + 1)] for x in range(12)],
     'vision_hparams': {'model_patch_size': 2}, 'bid': None},
    {'label': 'patch-ln1-bias', 'name': 'model.vision_tower.encoder.patch_ln1.bias',
     'data': [float(x) for x in range(12)],
     'vision_hparams': {'model_patch_size': 2}, 'bid': None},
    {'label': 'parent-vision-linear', 'name': 'model.vision_tower.encoder.x.linear.weight',
     'data': [[1.0, 2.0], [3.0, 4.0]], 'vision_hparams': {}, 'bid': 0},
]
for seed in range(64):
    rng = random.Random(0xB13726 + seed)
    for index in range(16):
        kind = rng.choice(['position', 'posnorm', 'dense', 'lnweight', 'lnbias', 'ordinary'])
        p = rng.choice([1, 2, 3])
        if kind == 'position':
            name = 'tower.pos_embedding'
            shape = (2, rng.choice([2, 3, 4]), rng.choice([2, 4]))
            hp = {}
        elif kind == 'posnorm':
            name = 'model.vision_tower.encoder.block.pos_norm.bias'
            shape = (2, 3)
            hp = {}
        elif kind == 'dense':
            name = 'model.vision_tower.encoder.patch_dense.weight'
            shape = (rng.choice([1, 2, 4]), p * p * 3)
            hp = {'model_patch_size': p}
        elif kind in ('lnweight', 'lnbias'):
            name = 'model.vision_tower.encoder.patch_ln1.' + ('weight' if kind == 'lnweight' else 'bias')
            shape = (p * p * 3, rng.choice([1, 2, 4]))
            hp = {'model_patch_size': p}
        else:
            name = 'model.vision_tower.encoder.block.linear.weight'
            shape = (2, 2)
            hp = {}
        values = [rng.randrange(-20, 21) / 4 for _ in range(np.prod(shape))]
        data = np.asarray(values, dtype=np.float32).reshape(shape).tolist()
        cases.append({'label': f'random-{seed}-{index}', 'name': name, 'data': data,
                      'vision_hparams': hp, 'bid': index})

for case in cases:
    case['expected'] = execute(case)
Path(sys.argv[1]).write_text(json.dumps(cases), encoding='utf-8')
print(f'generated {len(cases)} Gemma4 Unified multimodal transform cases from b13726')
