#!/usr/bin/env python3
"""Execute b13726 Gemma4VisionAudioModel.modify_tensors on tensor shapes.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import math
import random
import struct
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/gemma.py')
tree = ast.parse(source.read_text(encoding='utf-8'))
klass = next(node for node in tree.body
             if isinstance(node, ast.ClassDef) and node.name == 'Gemma4VisionAudioModel')
methods = [next(node for node in klass.body
                if isinstance(node, ast.FunctionDef) and node.name == name)
           for name in ('is_audio_tensor', 'modify_tensors')]
for method in methods:
    for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
        arg.annotation = None
    method.returns = None
stub = ast.parse('''
class MmprojModel:
    def map_tensor_name(self, name, try_suffixes):
        return name
class Gemma4VisionAudioModel(MmprojModel):
    pass
''')
stub.body[1].body = methods
embedding_class = next(node for node in tree.body
                       if isinstance(node, ast.ClassDef)
                       and node.name == 'EmbeddingGemma2VisionAudioModel')
embedding_method = next(node for node in embedding_class.body
                        if isinstance(node, ast.FunctionDef)
                        and node.name == 'modify_tensors')
for arg in (*embedding_method.args.posonlyargs, *embedding_method.args.args,
            *embedding_method.args.kwonlyargs):
    arg.annotation = None
embedding_method.returns = None
stub.body.append(ast.ClassDef(
    name='EmbeddingGemma2VisionAudioModel',
    bases=[ast.Name(id='Gemma4VisionAudioModel', ctx=ast.Load())],
    keywords=[], body=[embedding_method], decorator_list=[]))

def f32(value):
    return struct.unpack('<f', struct.pack('<f', value))[0]

def shape_of(value):
    return (() if not isinstance(value, list) else
            (len(value),) + (shape_of(value[0]) if value else (0,)))

def flatten(value):
    if isinstance(value, list):
        return [item for child in value for item in flatten(child)]
    return [value]

def reshape(values, dims):
    if not dims: return values[0]
    if len(dims) == 1: return list(values[:dims[0]])
    width = math.prod(dims[1:])
    return [reshape(values[index * width:(index + 1) * width], dims[1:])
            for index in range(dims[0])]

class FakeTensor:
    def __init__(self, data):
        self.data = data
        self.shape = shape_of(data)
    def unsqueeze(self, axis):
        return FakeTensor([self.data])
    def reshape(self, *dims):
        return FakeTensor(reshape(flatten(self.data), dims))
    def permute(self, *axes):
        out_shape = tuple(self.shape[axis] for axis in axes)
        out = []
        for flat_index in range(math.prod(out_shape)):
            out_index = []
            rest = flat_index
            for dim in reversed(out_shape):
                out_index.append(rest % dim)
                rest //= dim
            out_index.reverse()
            in_index = [0] * len(axes)
            for out_axis, in_axis in enumerate(axes):
                in_index[in_axis] = out_index[out_axis]
            value = self.data
            for index in in_index: value = value[index]
            out.append(value)
        return FakeTensor(reshape(out, out_shape))
    def contiguous(self): return self
    def tolist(self): return self.data

class Functional:
    @staticmethod
    def softplus(tensor):
        def apply(value):
            x = f32(value)
            result = x if x > 20.0 else math.log1p(math.exp(x))
            return f32(result)
        def visit(value):
            return [visit(item) for item in value] if isinstance(value, list) else apply(value)
        return FakeTensor(visit(tensor.data))

class NN: functional = Functional
class Torch:
    float32 = 'float32'
    nn = NN
    @staticmethod
    def tensor(data, dtype=None):
        def cast(value):
            return [cast(item) for item in value] if isinstance(value, list) else f32(value)
        return FakeTensor(cast(data))

torch = Torch()
scope = {'torch': torch}
exec(compile(ast.fix_missing_locations(stub), str(source), 'exec'), scope)

def execute(case):
    model = scope['Gemma4VisionAudioModel']()
    model.hparams_audio = {}
    try:
        tensor = torch.tensor(case['data'], dtype=torch.float32)
        outputs = list(model.modify_tensors(tensor, case['name'], case['bid']))
        return {'outputs': [[name, data.tolist(), list(data.shape)] for name, data in outputs]}
    except Exception as error:
        return {'error': f'{type(error).__name__}: {error}'}

def execute_embedding(case):
    model = scope['EmbeddingGemma2VisionAudioModel']()
    model.hparams_audio = {}
    try:
        tensor = torch.tensor(case['data'], dtype=torch.float32)
        name = case['name'].removeprefix('model.')
        outputs = list(model.modify_tensors(tensor, name, case['bid']))
        return {'outputs': [[name, data.tolist(), list(data.shape)]
                            for name, data in outputs]}
    except Exception as error:
        return {'error': f'{type(error).__name__}: {error}'}

cases = [
    {'label': 'scalar-audio-mix', 'name': 'model.audio_tower.input_mix', 'data': 0.25, 'bid': None},
    {'label': 'audio-scale-softplus', 'name': 'model.audio_tower.encoder.per_dim_scale',
     'data': [-20.0, -2.0, 0.0, 1.0, 25.0], 'bid': 0},
    {'label': 'audio-key-scale-softplus', 'name': 'model.audio_tower.encoder.per_dim_key_scale',
     'data': [[-1.0, 0.0], [1.0, 20.0]], 'bid': 1},
    {'label': 'audio-depthwise-conv',
     'name': 'model.audio_tower.encoder.lconv1d.depthwise_conv1d.weight',
     'data': [[[1.0, 2.0, 3.0]], [[4.0, 5.0, 6.0]]], 'bid': 2},
    {'label': 'audio-linear-name', 'name': 'model.audio_tower.encoder.audio.linear.weight',
     'data': [[1.0, 2.0], [3.0, 4.0]], 'bid': 0},
    {'label': 'vision-prefix-linear', 'name': 'model.vision_tower.encoder.blocks.0.linear.weight',
     'data': [[1.0, 2.0], [3.0, 4.0]], 'bid': 0},
    {'label': 'vision-layer-scalar', 'name': 'model.vision_tower.encoder.blocks.0.layer_scalar',
     'data': 1.0, 'bid': 0},
    {'label': 'vision-position-embedding', 'name': 'model.vision_tower.encoder.position_embedding_table',
     'data': [[0.0, 1.0], [2.0, 3.0]], 'bid': None},
    {'label': 'vision-patch-permute', 'name': 'model.vision_tower.encoder.patch_embedder.input_proj.weight',
     'data': [[float(value) for value in range(12)], [float(value + 12) for value in range(12)]], 'bid': None},
]
for seed in range(64):
    rng = random.Random(0xB13726 + seed)
    for index in range(16):
        branch = rng.choice(['audio-scale', 'audio-conv', 'audio-linear', 'vision-linear',
                             'vision-scalar', 'vision-patch', 'ordinary'])
        if branch == 'audio-scale':
            name = rng.choice(['model.audio_tower.x.per_dim_scale',
                               'model.embed_audio.x.per_dim_key_scale'])
            shape = rng.choice([(4,), (2, 3)])
        elif branch == 'audio-conv':
            name = 'model.audio_tower.x.lconv1d.depthwise_conv1d.weight'
            shape = (2, 1, 3)
        elif branch == 'audio-linear':
            name = 'model.audio_tower.x.linear.weight'
            shape = (2, 2)
        elif branch == 'vision-linear':
            name = 'model.vision_tower.encoder.x.linear.weight'
            shape = (2, 3)
        elif branch == 'vision-scalar':
            name = 'model.vision_tower.encoder.x.layer_scalar'
            shape = ()
        elif branch == 'vision-patch':
            name = 'model.vision_tower.encoder.x.patch_embedder.input_proj.weight'
            patch = rng.choice([1, 2, 3])
            shape = (2, patch * patch * 3)
        else:
            name = 'model.text.x.weight'
            shape = rng.choice([(3,), (2, 2)])
        count = 1
        for dim in shape: count *= dim
        values = [rng.choice([-20.0, -2.0, -0.25, 0.0, 0.5, 1.0, 20.0, 25.0])
                  for _ in range(count)]
        data = values
        for dim in reversed(shape[1:]):
            data = [data[offset:offset + dim] for offset in range(0, len(data), dim)]
        if not shape: data = values[0]
        cases.append({'label': f'random-{seed}-{index}', 'name': name,
                      'data': data, 'bid': rng.choice([None, index])})

for case in cases:
    case['expected'] = execute(case)
    case['embedding_expected'] = execute_embedding(case)
Path(sys.argv[1]).write_text(json.dumps(cases), encoding='utf-8')
print(f'generated {len(cases)} Gemma4 vision/audio modification cases from b13726')
