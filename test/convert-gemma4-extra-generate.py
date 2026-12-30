#!/usr/bin/env python3
"""Execute b13726 Gemma4Model.generate_extra_tensors on generated configs.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/gemma.py')
tree = ast.parse(source.read_text(encoding='utf-8'))
model_class = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                   and n.name == 'Gemma4Model')
method = next(n for n in model_class.body if isinstance(n, ast.FunctionDef)
              and n.name == 'generate_extra_tensors')
method.decorator_list = []
for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    arg.annotation = None
method.returns = None
node = ast.ClassDef(name='Gemma4Model', bases=[], keywords=[], body=[method], decorator_list=[])

class Tensor:
    def __init__(self, values): self.values = values

class Torch:
    float32 = object()
    @staticmethod
    def tensor(values, dtype=None): return Tensor(values)

class GGUF:
    MODEL_TENSOR = type('ModelTensor', (), {'ROPE_FREQS': 'rope_freqs'})

scope = {'torch': Torch, 'gguf': GGUF}
exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])),
             str(source), 'exec'), scope)

def execute(case):
    model = scope['Gemma4Model']()
    model.hparams = case['hparams']
    model.format_tensor_name = lambda tensor_type: tensor_type
    try:
        generated = list(model.generate_extra_tensors())
    except Exception as error:
        return {'error': f'{type(error).__name__}: {error}'}
    return {'outputs': [[name, tensor.values] for name, tensor in generated]}

cases = [
    {'label': 'explicit-dim', 'hparams': {'rope_parameters': {'full_attention': {
        'rope_type': 'proportional', 'partial_rotary_factor': .25}}, 'global_head_dim': 128}},
    {'label': 'per-layer-dim', 'hparams': {'rope_parameters': {'full_attention': {
        'rope_type': 'proportional', 'partial_rotary_factor': .5}},
        'layer_types': ['sliding_attention', 'full_attention'],
        'per_layer_config': {'1': {'head_dim': 64}}}},
    {'label': 'no-full-dim', 'hparams': {'rope_parameters': {'full_attention': {
        'rope_type': 'proportional', 'partial_rotary_factor': .25}}}},
    {'label': 'wrong-rope-type', 'hparams': {'rope_parameters': {'full_attention': {
        'rope_type': 'default', 'partial_rotary_factor': .25}}, 'global_head_dim': 128}},
]
for seed in range(64):
    rng = random.Random(0xB13726 + seed)
    for index in range(16):
        layers = [rng.choice(['full_attention', 'sliding_attention'])
                  for _ in range(rng.randrange(1, 10))]
        hp = {'rope_parameters': {'full_attention': {
                  'rope_type': 'proportional',
                  'partial_rotary_factor': rng.choice([.125, .25, .5, .75, 1.0])}},
              'layer_types': layers}
        if rng.random() < .6: hp['global_head_dim'] = rng.choice([64, 96, 128, 256])
        if rng.random() < .8:
            hp['per_layer_config'] = {str(i): {'head_dim': rng.choice([64, 96, 128, 256])}
                                      for i in range(rng.randrange(0, len(layers)))}
        cases.append({'label': f'random-{seed}-{index}', 'hparams': hp})
for case in cases: case['expected'] = execute(case)
Path(sys.argv[1]).write_text(json.dumps(cases), encoding='utf-8')
print(f'generated {len(cases)} Gemma4 extra-tensor cases from b13726 source')
