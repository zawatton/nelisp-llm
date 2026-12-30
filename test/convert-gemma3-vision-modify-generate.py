#!/usr/bin/env python3
"""Execute b13726 Gemma3VisionModel.modify_tensors.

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
mmproj = next(n for n in base_tree.body if isinstance(n, ast.ClassDef)
              and n.name == 'MmprojModel')
vision = next(n for n in gemma_tree.body if isinstance(n, ast.ClassDef)
              and n.name == 'Gemma3VisionModel')
base_modify = next(n for n in base.body if isinstance(n, ast.FunctionDef)
                   and n.name == 'modify_tensors')
map_name = next(n for n in base.body if isinstance(n, ast.FunctionDef)
                and n.name == 'map_tensor_name')
vision_modify = next(n for n in vision.body if isinstance(n, ast.FunctionDef)
                     and n.name == 'modify_tensors')
for method in (base_modify, map_name, vision_modify):
    method.decorator_list = []
    for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
        arg.annotation = None
    method.returns = None

class Tensor:
    def __init__(self, data): self.data = data
    def __add__(self, value): return Tensor(shift(self.data, value))

def shift(data, value):
    return [shift(item, value) for item in data] if isinstance(data, list) else data + value
def plain(value): return value.data if isinstance(value, Tensor) else value

base_node = ast.ClassDef(name='ModelBase', bases=[], keywords=[],
                         body=[base_modify, map_name], decorator_list=[])
mmproj_node = ast.ClassDef(name='MmprojModel', bases=[ast.Name(id='ModelBase', ctx=ast.Load())],
                           keywords=[], body=[ast.Pass()], decorator_list=[])
vision_node = ast.ClassDef(name='Gemma3VisionModel',
                           bases=[ast.Name(id='MmprojModel', ctx=ast.Load())],
                           keywords=[], body=[vision_modify], decorator_list=[])
scope = {'gguf': gguf, 'logger': type('Logger', (), {'info': staticmethod(lambda *_: None)})}
exec(compile(ast.fix_missing_locations(ast.Module(
    body=[base_node, mmproj_node, vision_node], type_ignores=[])),
    str(conversion / 'gemma.py'), 'exec'), scope)

def execute(case):
    model = scope['Gemma3VisionModel']()
    model.tensor_map = gguf.get_tensor_name_map(gguf.MODEL_ARCH.MMPROJ, 4)
    model.fuse_gate_up_exps = False
    model.fuse_qkv = False
    try:
        return {'outputs': [[name, plain(data)] for name, data in
                            model.modify_tensors(Tensor(case['data']),
                                                 case['name'], case['bid'])]}
    except Exception as error:
        return {'error': f'{type(error).__name__}: {error}'}

cases = []
def add(label, name, data, bid=None):
    case = {'label': label, 'name': name, 'data': data, 'bid': bid}
    case['expected'] = execute(case)
    cases.append(case)

add('soft-embedding-norm', 'mm.soft_emb_norm.weight', [0, -1, 2])
add('soft-embedding-norm-matrix', 'mm.soft_emb_norm.weight', [[0, 1], [-1, 2]], 0)
add('ordinary-patch-embedding', 'v.patch_embd.weight', [[1, 2], [3, 4]], 1)
add('substring-norm-match', 'mm.prefix.soft_emb_norm.weight.extra', [1, 2])
add('unmapped-error', 'unmapped.weight', [0, 1])

rng = random.Random(0xB13726)
for seed in range(128):
    rng.seed(0xB13726 + seed)
    for index in range(16):
        name = rng.choice(['mm.soft_emb_norm.weight', 'v.patch_embd.weight',
                           'v.post_ln.weight', 'mm.patch_embd.weight',
                           'unmapped.weight', 'mm.prefix.soft_emb_norm.weight'])
        shape = [rng.randrange(1, 5) for _ in range(rng.randrange(0, 3))]
        def make_data(dimensions):
            if not dimensions: return rng.randrange(-10, 11)
            return [make_data(dimensions[1:]) for _ in range(dimensions[0])]
        add(f'random-{seed}-{index}', name, make_data(shape), rng.choice([None, 0, 2]))

Path(sys.argv[1]).write_text(json.dumps(cases, ensure_ascii=True), encoding='utf-8')
print(f'generated {len(cases)} Gemma3 vision modify cases from b13726 source')
