#!/usr/bin/env python3
"""Execute b13726 Gemma4DSparkModel.generate_extra_tensors on varied inputs.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/gemma.py')
tree = ast.parse(source.read_text(encoding='utf-8'))
klass = next(node for node in tree.body
             if isinstance(node, ast.ClassDef) and node.name == 'Gemma4DSparkModel')
method = next(node for node in klass.body
              if isinstance(node, ast.FunctionDef) and node.name == 'generate_extra_tensors')
for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    arg.annotation = None
method.returns = None
stub = ast.parse('''
class DFlashModel:
    pass
class Gemma4DSparkModel(DFlashModel):
    pass
''')
stub.body[1].body = [method]

class TensorNames:
    ROPE_FREQS = 'rope_freqs'
class ModelArch:
    MODEL_TENSOR = TensorNames
class Gguf:
    MODEL_TENSOR = TensorNames
class Torch:
    float32 = 'float32'
    @staticmethod
    def tensor(values, dtype=None):
        return values

scope = {'torch': Torch, 'gguf': Gguf}
exec(compile(ast.fix_missing_locations(stub), str(source), 'exec'), scope)

def execute(case):
    model = scope['Gemma4DSparkModel']()
    model.hparams = case['hparams']
    model.rope_parameters = case['rope_parameters']
    model.format_tensor_name = lambda key: key
    try:
        return {'outputs': list(model.generate_extra_tensors())}
    except Exception as error:
        return {'error': f'{type(error).__name__}: {error}'}

def case(label, dim, rope_type='proportional', fraction='missing'):
    rope = {'rope_type': rope_type}
    if fraction != 'missing': rope['partial_rotary_factor'] = fraction
    return {'label': label, 'hparams': {'global_head_dim': dim}, 'rope_parameters': rope}

cases = [case('default-quarter', 128), case('half-rotation', 64, fraction=0.5),
         case('full-rotation', 32, fraction=1.0), case('inert-default-rope', 64, 'default'),
         case('inert-other-rope', 64, 'linear'), case('invalid-zero', 64, fraction=0.0),
         case('invalid-negative', 64, fraction=-0.25), case('invalid-over-one', 64, fraction=1.25),
         case('invalid-odd-rotary-count', 64, fraction=0.1),
         case('invalid-string-factor', 64, fraction='0.5'), case('boolean-factor-true', 32, fraction=True),
         case('boolean-factor-false', 32, fraction=False), case('boolean-head-dim', True)]
for seed in range(64):
    rng = random.Random(0xD5A4C + seed)
    for index in range(16):
        dim = rng.choice([16, 32, 48, 64, 96, 128, True, False])
        rope_type = rng.choice(['proportional', 'default', 'linear'])
        fraction = rng.choice(['missing', 0.125, 0.25, 0.5, 0.75, 1.0, 0.0, -0.5, 1.5, 'bad'])
        cases.append(case(f'random-{seed}-{index}', dim, rope_type, fraction))

for test_case in cases:
    test_case['expected'] = execute(test_case)
Path(sys.argv[1]).write_text(json.dumps(cases), encoding='utf-8')
print(f'generated {len(cases)} Gemma4 DSpark extra-tensor cases from b13726')
