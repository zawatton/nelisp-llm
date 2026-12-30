#!/usr/bin/env python3
"""Execute b13726 Jais tensor modifications against the GGUF name map.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import math
import random
import sys
from pathlib import Path

import gguf

conversion = Path('/tmp/llama-ref/src/conversion')
base_tree = ast.parse((conversion / 'base.py').read_text(encoding='utf-8'))
jais_tree = ast.parse((conversion / 'jais.py').read_text(encoding='utf-8'))
base = next(n for n in base_tree.body if isinstance(n, ast.ClassDef)
            and n.name == 'ModelBase')
jais = next(n for n in jais_tree.body if isinstance(n, ast.ClassDef)
            and n.name == 'JaisModel')
base_method = next(n for n in base.body if isinstance(n, ast.FunctionDef)
                   and n.name == 'modify_tensors')
base_map = next(n for n in base.body if isinstance(n, ast.FunctionDef)
                and n.name == 'map_tensor_name')
base_format = next(n for n in base.body if isinstance(n, ast.FunctionDef)
                   and n.name == 'format_tensor_name')
jais_method = next(n for n in jais.body if isinstance(n, ast.FunctionDef)
                   and n.name == 'modify_tensors')
for method in (base_method, base_map, base_format, jais_method):
    for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
        arg.annotation = None
    method.returns = None

class Tensor:
    def __init__(self, data): self.data = data
    def transpose(self, dim0, dim1):
        if (dim0, dim1) != (1, 0): raise ValueError('unexpected transpose axes')
        if not isinstance(self.data, list) or not self.data:
            raise ValueError('unexpected empty transpose')
        if not isinstance(self.data[0], list): raise ValueError('unexpected rank')
        width = len(self.data[0])
        return Tensor([[row[col] for row in self.data] for col in range(width)])
    def __getitem__(self, index): return Scalar(self.data[index])
    def __mul__(self, other): return Tensor(scale(self.data, other))

class Scalar:
    def __init__(self, value): self.value = value
    def item(self): return self.value

def scale(data, factor):
    return [scale(value, factor) for value in data] if isinstance(data, list) else data * factor

class Logger:
    @staticmethod
    def debug(_message): pass

class ModelBase:
    pass

class TextModel(ModelBase):
    pass

scope = {'gguf': gguf, 'math': math, 'logger': Logger}
model_base = ast.ClassDef(name='ModelBase', bases=[], keywords=[],
                          body=[base_method, base_map, base_format],
                          decorator_list=[])
text_model = ast.ClassDef(name='TextModel', bases=[ast.Name(id='ModelBase', ctx=ast.Load())],
                          keywords=[], body=[ast.Pass()], decorator_list=[])
jais_model = ast.ClassDef(name='JaisModel', bases=[ast.Name(id='TextModel', ctx=ast.Load())],
                          keywords=[], body=[jais_method], decorator_list=[])
module = ast.Module(body=[model_base, text_model, jais_model], type_ignores=[])
exec(compile(ast.fix_missing_locations(module), str(conversion / 'jais.py'), 'exec'), scope)

def make_tensor(value): return Tensor(value)
def plain(value): return value.data if isinstance(value, Tensor) else value

class Model:
    def __new__(cls, blocks, hparams, embeddings_scale, width_scale, max_bias):
        model = object.__new__(scope['JaisModel'])
        model.block_count = blocks
        model.hparams = hparams
        model.model_arch = gguf.MODEL_ARCH.JAIS
        model.tensor_map = gguf.get_tensor_name_map(gguf.MODEL_ARCH.JAIS, blocks)
        model.embeddings_scale = embeddings_scale
        model.width_scale = width_scale
        model.max_alibi_bias = max_bias
        model.fuse_gate_up_exps = False
        model.fuse_qkv = False
        return model

def execute(case):
    model = Model(case['blocks'], case['hparams'], case['embeddings_scale'],
                  case['width_scale'], case['max_alibi_bias'])
    try:
        outputs = [(name, plain(data)) for name, data in
                   model.modify_tensors(make_tensor(case['data']), case['name'], case['bid'])]
    except Exception as exc:
        return {'error': f'{type(exc).__name__}: {exc}'}
    return {'outputs': outputs, 'max_alibi_bias': model.max_alibi_bias}

cases = []
def add(label, name, data, bid=0, hparams=None, emb=1.5, width=0.5, max_bias=8.0):
    case = {'label': label, 'name': name, 'data': data, 'bid': bid,
            'blocks': 4, 'hparams': hparams or {'n_head': 8},
            'embeddings_scale': emb, 'width_scale': width, 'max_alibi_bias': max_bias}
    case['expected'] = execute(case)
    cases.append(case)

add('fused-attention-transpose', 'transformer.h.0.attn.c_attn.weight',
    [[1, 2, 3], [4, 5, 6]])
add('attention-output-transpose', 'transformer.h.0.attn.c_proj.weight',
    [[1, 2], [3, 4], [5, 6]])
add('mlp-up-transpose', 'transformer.h.0.mlp.c_fc.weight', [[1, 2, 3], [4, 5, 6]])
add('mlp-gate-transpose', 'transformer.h.0.mlp.c_fc2.weight', [[1, 2], [3, 4]])
add('embedding-scale', 'transformer.wte.weight', [[2, 4], [6, 8]], None)
add('output-scale', 'lm_head.weight', [[2, 4], [6, 8]], None)
add('ordinary-weight', 'transformer.h.1.ln_1.weight', [1, 2, 3], 1)
add('alibi-update', 'relative_pe.slopes', [0.5], None, {'n_head': 8})

rng = random.Random(0xB13726)
names = ['transformer.h.{bid}.attn.c_attn.weight',
         'transformer.h.{bid}.attn.c_proj.weight',
         'transformer.h.{bid}.mlp.c_fc.weight',
         'transformer.h.{bid}.mlp.c_fc2.weight',
         'transformer.h.{bid}.ln_1.weight']
for seed in range(32):
    rng.seed(0xB13726 + seed)
    for index in range(40):
        bid = rng.randrange(4)
        rows, cols = rng.randrange(1, 5), rng.randrange(1, 5)
        data = [[rng.randrange(-5, 6) for _ in range(cols)] for _ in range(rows)]
        name = rng.choice(names).format(bid=bid)
        if rng.randrange(5) == 0:
            name, data, bid = 'transformer.wte.weight', data, None
        elif rng.randrange(5) == 0:
            name, data, bid = 'lm_head.weight', data, None
        elif rng.randrange(5) == 0:
            name, data = 'relative_pe.slopes', [2.0 ** rng.randrange(-8, 5)]
        add(f'random-{seed}-{index}', name, data, bid,
            {'n_head': rng.randrange(1, 65)}, rng.choice([0, 0.5, 1, 2]),
            rng.choice([0, 0.25, 1, 3]), rng.choice([-4, 0, 8, 32]))

out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} Jais modify cases from b13726 source')
