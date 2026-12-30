#!/usr/bin/env python3
"""Execute b13726 EmbeddingGemma.generate_extra_tensors.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

import gguf

source = Path('/tmp/llama-ref/src/conversion/gemma.py')
tree = ast.parse(source.read_text(encoding='utf-8'))
base_tree = ast.parse(Path('/tmp/llama-ref/src/conversion/base.py')
                      .read_text(encoding='utf-8'))
base = next(n for n in base_tree.body if isinstance(n, ast.ClassDef)
            and n.name == 'ModelBase')
embedding = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                 and n.name == 'EmbeddingGemma')
map_name = next(n for n in base.body if isinstance(n, ast.FunctionDef)
                and n.name == 'map_tensor_name')
prefix = next(n for n in embedding.body if isinstance(n, ast.FunctionDef)
              and n.name == '_get_dense_prefix')
method = next(n for n in embedding.body if isinstance(n, ast.FunctionDef)
              and n.name == 'generate_extra_tensors')
method.body = [statement for statement in method.body
               if not isinstance(statement, ast.ImportFrom)]
for node in (map_name, method):
    node.decorator_list = []
    for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
        arg.annotation = None
    node.returns = None
for arg in (*prefix.args.posonlyargs, *prefix.args.args, *prefix.args.kwonlyargs):
    arg.annotation = None
prefix.returns = None

class Tensor:
    def __init__(self, data): self.data = data
    def clone(self): return Tensor(self.data)

class ModelPath:
    def __init__(self, path): self.path = path
    def __truediv__(self, child): return ModelPath(f'{self.path}/{child}')

scope = {'gguf': gguf, 'files': {}}
def load_file(path):
    return {name: Tensor(value) for name, value in scope['files'][path.path].items()}
scope['load_file'] = load_file
node = ast.ClassDef(name='EmbeddingGemma', bases=[], keywords=[],
                    body=[map_name, prefix, method], decorator_list=[])
exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])),
             str(source), 'exec'), scope)

def plain(value): return value.data if isinstance(value, Tensor) else value
def execute(case):
    model = scope['EmbeddingGemma']()
    model.dir_model = ModelPath('/model')
    model.module_paths = case['module_paths']
    model.tensor_map = gguf.get_tensor_name_map(gguf.MODEL_ARCH.GEMMA_EMBEDDING, 4)
    scope['files'] = {f'/model/{path}/model.safetensors': tensors
                      for path, tensors in case['tensors'].items()}
    try:
        return {'outputs': [[name, plain(tensor)]
                            for name, tensor in model.generate_extra_tensors()]}
    except Exception as error:
        return {'error': f'{type(error).__name__}: {error}'}

cases = []
def add(label, module_paths, tensors):
    entries = [[path, name, value] for path, values in tensors.items()
               for name, value in values.items()]
    case = {'label': label, 'module_paths': module_paths, 'tensors': tensors,
            'tensor_entries': entries}
    case['expected'] = execute(case)
    del case['tensors']
    cases.append(case)

add('dense-2-weight', ['2_Dense'], {'2_Dense': {'linear_out.weight': [1, 2]}})
add('dense-3-weight', ['3_Dense'], {'3_Dense': {'linear_out.weight': [[3], [4]]}})
add('skip-bias', ['2_Dense'], {'2_Dense': {'linear_out.bias': [1, 2]}})
add('skip-non-weight', ['3_Dense'], {'3_Dense': {'linear.scale': [9]}})
add('replace-every-linear', ['2_Dense'],
    {'2_Dense': {'linear.linear_out.weight': [5]}})
add('missing-map-entry', ['2_Dense'], {'2_Dense': {'mystery.weight': [1]}})
add('module-order', ['3_Dense', '2_Dense'], {
    '2_Dense': {'linear_out.weight': [2]},
    '3_Dense': {'linear_out.weight': [3]}})

rng = random.Random(0xB13726)
for seed in range(64):
    rng.seed(0xB13726 + seed)
    for index in range(20):
        paths = rng.sample(['2_Dense', '3_Dense'], rng.randrange(1, 3))
        tensors = {}
        for path in paths:
            selected = {}
            for _ in range(rng.randrange(0, 6)):
                name = rng.choice(['linear_out.weight', 'linear.weight', 'linear.bias',
                                   'norm.weight', 'linear.linear_out.weight',
                                   'unmapped.weight', 'scale'])
                shape = [rng.randrange(1, 3) for _ in range(rng.randrange(0, 3))]
                def make_data(dimensions):
                    if not dimensions: return rng.randrange(-20, 21)
                    return [make_data(dimensions[1:])
                            for _ in range(dimensions[0])]
                data = make_data(shape)
                selected[name] = data
            tensors[path] = selected
        add(f'random-{seed}-{index}', paths, tensors)

Path(sys.argv[1]).write_text(json.dumps(cases, ensure_ascii=True), encoding='utf-8')
print(f'generated {len(cases)} EmbeddingGemma tensor cases from b13726 source')
