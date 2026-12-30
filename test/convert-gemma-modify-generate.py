#!/usr/bin/env python3
"""Execute b13726 GemmaModel.modify_tensors against its generic parent.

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
models = {name: next(n for n in gemma_tree.body if isinstance(n, ast.ClassDef)
                     and n.name == name) for name in ('GemmaModel', 'Gemma2Model')}
methods = [next(n for n in base.body if isinstance(n, ast.FunctionDef) and n.name == name)
           for name in ('modify_tensors', 'map_tensor_name')]
model_methods = {name: next(n for n in model.body if isinstance(n, ast.FunctionDef)
                            and n.name == 'modify_tensors') for name, model in models.items()}
methods.extend(model_methods.values())
for method in methods:
    for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
        arg.annotation = None
    method.returns = None

class Tensor:
    def __init__(self, data): self.data = data
    def __add__(self, offset): return Tensor(shift(self.data, offset))

def shift(data, offset):
    return [shift(value, offset) for value in data] if isinstance(data, list) else data + offset
def plain(value): return value.data if isinstance(value, Tensor) else value

base_node = ast.ClassDef(name='ModelBase', bases=[], keywords=[], body=methods[:2],
                         decorator_list=[])
text_node = ast.ClassDef(name='TextModel', bases=[ast.Name(id='ModelBase', ctx=ast.Load())],
                         keywords=[], body=[ast.Pass()], decorator_list=[])
gemma_nodes = [ast.ClassDef(name=name, bases=[ast.Name(id='TextModel', ctx=ast.Load())],
                            keywords=[], body=[method], decorator_list=[])
               for name, method in model_methods.items()]
scope = {'gguf': gguf, 'torch': object()}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base_node, text_node, *gemma_nodes],
                                                  type_ignores=[])),
             str(conversion / 'gemma.py'), 'exec'), scope)

def execute(case):
    model = object.__new__(scope[case['model']])
    arch = gguf.MODEL_ARCH.GEMMA if case['model'] == 'GemmaModel' else gguf.MODEL_ARCH.GEMMA2
    model.tensor_map = gguf.get_tensor_name_map(arch, 4)
    model.fuse_gate_up_exps = False
    model.fuse_qkv = False
    try:
        outputs = [(name, plain(data)) for name, data in
                   model.modify_tensors(Tensor(case['data']), case['name'], case['bid'])]
    except Exception as exc:
        return {'error': f'{type(exc).__name__}: {exc}'}
    return {'outputs': outputs}

cases = []
def add(label, name, data, bid=0):
    for model_name in models:
        case = {'label': label, 'model': model_name, 'name': name,
                'data': data, 'bid': bid}
        case['expected'] = execute(case); cases.append(case)

add('attention-norm-shift', 'model.layers.0.input_layernorm.weight', [0, 1, -1])
add('ffn-norm-shift', 'model.layers.0.post_attention_layernorm.weight', [[0, 2]])
add('attention-projection-unchanged', 'model.layers.0.self_attn.q_proj.weight', [[1, 2], [3, 4]])
add('embedding-unchanged', 'model.embed_tokens.weight', [[1, 2], [3, 4]], None)
add('non-norm-correction-name', 'model.layers.0.e_score_correction_bias', [1, 2])

rng = random.Random(0xB13726)
names = [
    'model.layers.{bid}.input_layernorm.weight',
    'model.layers.{bid}.post_attention_layernorm.weight',
    'model.layers.{bid}.self_attn.q_proj.weight',
    'model.layers.{bid}.self_attn.k_proj.weight',
    'model.layers.{bid}.mlp.up_proj.weight',
    'model.embed_tokens.weight',
]
for seed in range(32):
    rng.seed(0xB13726 + seed)
    for index in range(40):
        bid = rng.randrange(4)
        shape = rng.choice([(1,), (2,), (2, 3), (3, 2), (1, 2, 1)])
        data = rng.randrange(-4, 5)
        for dim in reversed(shape):
            data = [data + n for n in range(dim)] if not isinstance(data, list) else [data[:] for _ in range(dim)]
        name = rng.choice(names).format(bid=bid)
        if name == 'model.embed_tokens.weight': bid = None
        add(f'random-{seed}-{index}', name, data, bid)

out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} Gemma-family modify cases from b13726 source')
