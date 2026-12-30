#!/usr/bin/env python3
"""Execute b13726 Gemma4Model.modify_tensors on varied names.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/gemma.py')
tree = ast.parse(source.read_text(encoding='utf-8'))
classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
method = next(n for n in classes['Gemma4Model'].body
              if isinstance(n, ast.FunctionDef) and n.name == 'modify_tensors')
method.decorator_list = []
for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    arg.annotation = None
method.returns = None
stubs = ast.parse('''
class ModelBase:
    def modify_tensors(self, data, name, bid): yield name, data
class Gemma3Model(ModelBase):
    def modify_tensors(self, data, name, bid):
        yield from ModelBase.modify_tensors(self, data, name, bid)
class Gemma4Model(Gemma3Model):
    pass
''')
stubs.body[-1].body = [method]
scope = {'gguf': type('GGUF', (), {'MODEL_TENSOR': type('ModelTensor', (), {
    'FFN_GATE_INP': 'FFN_GATE_INP', 'FFN_DOWN_EXP': 'FFN_DOWN_EXP'})})}
exec(compile(ast.fix_missing_locations(stubs), str(source), 'exec'), scope)

def execute(case):
    model = scope['Gemma4Model']()
    def format_tensor_name(tensor_type, bid, suffix):
        if bid is None: raise AssertionError()
        return (f'blk.{bid}.ffn_gate_inp{suffix}' if tensor_type == 'FFN_GATE_INP'
                else f'blk.{bid}.ffn_down_exps{suffix}')
    model.format_tensor_name = format_tensor_name
    try:
        outputs = list(model.modify_tensors(case['data'], case['name'], case['bid']))
    except Exception as error:
        return {'error': f'{type(error).__name__}: {error}'}
    return {'outputs': [[name, data] for name, data in outputs]}

cases = [
    {'label': 'router-scale', 'name': 'model.layers.3.router.scale', 'bid': 3, 'data': [1.0, 2.0]},
    {'label': 'expert-scale', 'name': 'model.layers.4.experts.0.per_expert_scale', 'bid': 4, 'data': [2.0]},
    {'label': 'ordinary', 'name': 'model.layers.1.input_layernorm.weight', 'bid': 1, 'data': [1, 2]},
    {'label': 'router-no-bid', 'name': 'model.layers.3.router.scale', 'bid': None, 'data': [1]},
    {'label': 'expert-no-bid', 'name': 'model.layers.4.per_expert_scale', 'bid': None, 'data': [2]},
]
for seed in range(64):
    rng = random.Random(0xB13726 + seed)
    for index in range(16):
        kind = rng.choice(['router.scale', 'per_expert_scale', 'ordinary'])
        name = (f'model.layers.{rng.randrange(12)}.router.scale' if kind == 'router.scale'
                else f'model.layers.{rng.randrange(12)}.experts.{rng.randrange(8)}.per_expert_scale'
                if kind == 'per_expert_scale' else f'model.layers.{rng.randrange(12)}.norm.weight')
        cases.append({'label': f'random-{seed}-{index}', 'name': name,
                      'bid': rng.choice([None, 0, 1, 3, 7]),
                      'data': [rng.randrange(-4, 5) for _ in range(rng.randrange(1, 5))]})
for case in cases: case['expected'] = execute(case)
Path(sys.argv[1]).write_text(json.dumps(cases), encoding='utf-8')
print(f'generated {len(cases)} Gemma4 modify cases from b13726 source')
