#!/usr/bin/env python3
"""Execute b13726 Gemma3VisionModel.tensor_force_quant.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

import gguf

conversion = Path('/tmp/llama-ref/src/conversion')
base_tree = ast.parse((conversion / 'base.py').read_text(encoding='utf-8'))
gemma_tree = ast.parse((conversion / 'gemma.py').read_text(encoding='utf-8'))
base = next(n for n in base_tree.body if isinstance(n, ast.ClassDef) and n.name == 'ModelBase')
mmproj = next(n for n in base_tree.body if isinstance(n, ast.ClassDef) and n.name == 'MmprojModel')
vision = next(n for n in gemma_tree.body if isinstance(n, ast.ClassDef)
              and n.name == 'Gemma3VisionModel')
force = next(n for n in base.body if isinstance(n, ast.FunctionDef)
             and n.name == 'tensor_force_quant')
requires_f32 = next(n for n in base.body if isinstance(n, ast.FunctionDef)
                    and n.name == '_tensor_requires_f32')
vision_force = next(n for n in vision.body if isinstance(n, ast.FunctionDef)
                    and n.name == 'tensor_force_quant')
for method in (force, requires_f32, vision_force):
    method.decorator_list = []
    for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
        arg.annotation = None
    method.returns = None
match = ast.parse('def match_model_tensor_name(self, *args):\n    return False\n').body[0]
base_node = ast.ClassDef(name='ModelBase', bases=[], keywords=[],
                         body=[force, requires_f32, match], decorator_list=[])
mmproj_node = ast.ClassDef(name='MmprojModel', bases=[ast.Name(id='ModelBase', ctx=ast.Load())],
                           keywords=[], body=[ast.Pass()], decorator_list=[])
vision_node = ast.ClassDef(name='Gemma3VisionModel',
                           bases=[ast.Name(id='MmprojModel', ctx=ast.Load())],
                           keywords=[], body=[vision_force], decorator_list=[])
scope = {'gguf': gguf}
exec(compile(ast.fix_missing_locations(ast.Module(
    body=[base_node, mmproj_node, vision_node], type_ignores=[])),
    str(conversion / 'gemma.py'), 'exec'), scope)

def execute(case):
    model = scope['Gemma3VisionModel']()
    model._fp8_e4m3_preserved = set(case['fp8_preserved'])
    model._fp8_dequantized = set(case['fp8_dequantized'])
    model._fp8_as_q8 = case['fp8_as_q8']
    result = model.tensor_force_quant(case['name'], case['new_name'],
                                      case['bid'], case['n_dims'])
    return result.name if isinstance(result, gguf.GGMLQuantizationType) else result

cases = []
def add(name, new_name='ordinary.weight', n_dims=2, *, preserved=None,
        dequantized=None, as_q8=False, bid=0):
    case = {'name': name, 'new_name': new_name, 'n_dims': n_dims,
            'fp8_preserved': preserved or [], 'fp8_dequantized': dequantized or [],
            'fp8_as_q8': as_q8, 'bid': bid}
    case['expected'] = execute(case)
    cases.append(case)

add('input_projection.weight')
add('prefix.input_projection_2.weight')
add('model.embeddings.position.weight')
add('input_projection.embeddings.weight')
add('ordinary.weight')
add('preserved.fp8', preserved=['preserved.fp8'])
add('preserved.norm.weight', new_name='ordinary.norm.weight', preserved=['preserved.norm.weight'])
add('dequantized.fp8', dequantized=['dequantized.fp8'], as_q8=True)
add('dequantized.rank-one', dequantized=['dequantized.rank-one'], as_q8=True, n_dims=1)
add('preserved.rank-one', preserved=['preserved.rank-one'], n_dims=1)

for seed in range(128):
    rng = random.Random(0xB13726 + seed)
    for index in range(16):
        name = rng.choice(['input_projection.weight', 'model.embeddings.weight',
                           f'layer.{index}.weight', 'layer.norm.weight',
                           f'fp8.{seed}.{index}', 'ordinary.bias'])
        new_name = rng.choice(['ordinary.weight', 'dense.weight', 'layer.norm.weight'])
        n_dims = rng.randrange(0, 5)
        preserved = [name] if rng.random() < .2 else []
        dequantized = [name] if rng.random() < .2 else []
        add(name, new_name, n_dims, preserved=preserved,
            dequantized=dequantized, as_q8=rng.random() < .5,
            bid=rng.choice([None, 0, 2]))

Path(sys.argv[1]).write_text(json.dumps(cases, ensure_ascii=True), encoding='utf-8')
print(f'generated {len(cases)} Gemma3 vision quant cases from b13726 source')
