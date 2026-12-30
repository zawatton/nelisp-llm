#!/usr/bin/env python3
"""Execute b13726 Gemma4DSparkModel.modify_tensors on varied names/data.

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
              if isinstance(node, ast.FunctionDef) and node.name == 'modify_tensors')
for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    arg.annotation = None
method.returns = None
stub = ast.parse('''
class DFlashModel:
    def modify_tensors(self, data_torch, name, bid):
        yield name, data_torch
class Gemma4DSparkModel(DFlashModel):
    pass
''')
stub.body[1].body = [method]

class TensorNames:
    ATTN_POST_NORM = 'attn_post_norm'
    FFN_NORM = 'ffn_norm'
class GGUF:
    MODEL_TENSOR = TensorNames

scope = {'gguf': GGUF}
exec(compile(ast.fix_missing_locations(stub), str(source), 'exec'), scope)

def execute(case):
    model = scope['Gemma4DSparkModel']()
    def format_name(key, bid):
        if bid is None: raise AssertionError()
        suffix = {'attn_post_norm': 'post_attention_norm', 'ffn_norm': 'ffn_norm'}[key]
        return f'blk.{bid}.{suffix}.weight'
    model.format_tensor_name = format_name
    try:
        return {'outputs': [[name, data] for name, data in
                            model.modify_tensors(case['data'], case['name'], case['bid'])]}
    except Exception as error:
        return {'error': f'{type(error).__name__}: {error}'}

names = ['model.layers.0.post_attention_layernorm.weight',
         'model.layers.0.pre_feedforward_layernorm.weight',
         'model.layers.4.self_attn.q_proj.weight', 'model.layers.2.mlp.down_proj.weight']
cases = [{'label': f'hand-{index}', 'name': name,
          'bid': 0 if index < 2 else 2,
          'data': [[index + 0.25, -index - 0.5], [0, 1]]}
         for index, name in enumerate(names)]
cases.extend([
    {'label': 'missing-bid-post-attention', 'name': names[0], 'bid': None, 'data': [1.0]},
    {'label': 'missing-bid-pre-feedforward', 'name': names[1], 'bid': None, 'data': [2.0]},
])
for seed in range(64):
    rng = random.Random(0xD5A4C + seed)
    for index in range(16):
        kind = rng.choice(['post', 'pre', 'ordinary'])
        if kind == 'post': name = f'model.layers.{index}.post_attention_layernorm.weight'
        elif kind == 'pre': name = f'model.layers.{index}.pre_feedforward_layernorm.weight'
        else: name = f'model.layers.{index}.self_attn.q_proj.weight'
        shape = rng.choice([(1,), (2, 2), (4, 3), (1, 2, 2)])
        count = 1
        for dim in shape: count *= dim
        values = [rng.randrange(-9, 10) / 4 for _ in range(count)]
        data = values
        for dim in reversed(shape[1:]):
            data = [data[offset:offset + dim] for offset in range(0, len(data), dim)]
        cases.append({'label': f'random-{seed}-{index}', 'name': name,
                      'bid': None if rng.random() < .1 and kind != 'ordinary' else index,
                      'data': data})

for case in cases:
    case['expected'] = execute(case)
Path(sys.argv[1]).write_text(json.dumps(cases), encoding='utf-8')
print(f'generated {len(cases)} Gemma4 DSpark tensor modification cases from b13726')
