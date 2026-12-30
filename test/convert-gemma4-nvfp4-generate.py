#!/usr/bin/env python3
"""Execute b13726 Gemma4 NVFP4 pre-scaling over source tensor tables.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import random
import re
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/gemma.py')
tree = ast.parse(source.read_text(encoding='utf-8'))
gemma4 = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Gemma4Model')
base_tree = ast.parse(Path('/tmp/llama-ref/src/conversion/base.py').read_text(encoding='utf-8'))
base = next(n for n in base_tree.body if isinstance(n, ast.ClassDef) and n.name == 'ModelBase')
method = next(n for n in gemma4.body if isinstance(n, ast.FunctionDef)
              and n.name == '_generate_nvfp4_tensors')
find_hparam = next(n for n in base.body if isinstance(n, ast.FunctionDef)
                   and n.name == 'find_hparam')
for fn in (method, find_hparam):
    fn.decorator_list = []
    for arg in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs): arg.annotation = None
    fn.returns = None
stubs = ast.parse('''
class ModelBase:
    pass
class Gemma3Model(ModelBase):
    def _generate_nvfp4_tensors(self):
        self.results = {name: generator().data for name, generator in self.model_tensors.items()}
class Gemma4Model(Gemma3Model):
    pass
''')
stubs.body[0].body = [find_hparam]
stubs.body[-1].body = [method]

class Tensor:
    def __init__(self, data): self.data = data
    def __getitem__(self, index): return self.data[index]
    def __mul__(self, other):
        def mul(value):
            if isinstance(value, list): return [mul(child) for child in value]
            return value * other
        return Tensor(mul(self.data))

scope = {'re': re, 'Tensor': Tensor}
exec(compile(ast.fix_missing_locations(stubs), str(source), 'exec'), scope)

def execute(case):
    model = scope['Gemma4Model']()
    model.hparams = case['hparams']
    model.model_tensors = {row[0]: (lambda data=row[2]: Tensor(data)) for row in case['records']}
    try: model._generate_nvfp4_tensors()
    except Exception as error: return {'error': f'{type(error).__name__}: {error}'}
    return {'records': [[name, generator().data]
                        for name, generator in model.model_tensors.items()]}

cases = [
    {'label': 'all-scale-pairs', 'hparams': {'num_experts': 3}, 'records': [
        ['model.layers.2.router.per_expert_scale', 'float32', [2.0, 3.0, 4.0]],
        *[[f'model.layers.2.experts.{i}.down_proj.weight_scale_2', 'float32', 1.5]
          for i in range(3)]]},
    {'label': 'no-scale-pairs', 'hparams': {'num_experts': 2}, 'records': [
        ['model.layers.1.router.per_expert_scale', 'float32', [2.0, 3.0]]]},
    {'label': 'partial-scale-pairs', 'hparams': {'num_experts': 3}, 'records': [
        ['model.layers.4.router.per_expert_scale', 'float32', [2.0, 3.0, 4.0]],
        ['model.layers.4.experts.0.down_proj.weight_scale_2', 'float32', 1.0]]},
    {'label': 'no-layer-index', 'hparams': {'num_experts': 2}, 'records': [
        ['router.per_expert_scale', 'float32', [2.0, 3.0]]]},
]
for seed in range(64):
    rng = random.Random(0xB13726 + seed)
    for index in range(16):
        n = rng.randrange(0, 6)
        layer = rng.randrange(0, 12)
        records = [[f'model.layers.{layer}.router.per_expert_scale', 'float32',
                    [rng.choice([.5, 1.0, 2.0, 4.0]) for _ in range(n)]]]
        present_count = rng.choice([0, n, max(0, n - 1)])
        for expert in range(present_count):
            records.append([f'model.layers.{layer}.experts.{expert}.down_proj.weight_scale_2',
                            'float32', rng.choice([.25, .5, 1.0, 2.0])])
        cases.append({'label': f'random-{seed}-{index}',
                      'hparams': {rng.choice(['num_local_experts', 'num_experts', 'n_routed_experts']): n},
                      'records': records})
for case in cases: case['expected'] = execute(case)
Path(sys.argv[1]).write_text(json.dumps(cases), encoding='utf-8')
print(f'generated {len(cases)} Gemma4 NVFP4 cases from b13726 source')
