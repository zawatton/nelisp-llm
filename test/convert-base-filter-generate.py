#!/usr/bin/env python3
"""Execute b13726 ModelBase.filter_tensors on hand and random names.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/base.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
base = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ModelBase')
method = next(n for n in base.body if isinstance(n, ast.FunctionDef)
              and n.name == 'filter_tensors')
method.decorator_list = []
for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    arg.annotation = None
method.returns = None
namespace = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
             str(source), 'exec'), namespace)
reference = namespace['filter_tensors']

cases = []
def add(name):
    sentinel = object()
    returned = reference(None, (name, sentinel))
    case = {'name': name, 'expected': returned[0], 'sentinel_retained': returned[1] is sentinel}
    cases.append(case)

hand = [
    '', 'plain.weight', 'language_model.weight', 'language_model.',
    'language_model.model.layers.0.weight',
    'prefix.language_model.model.layers.0.weight',
    'language_model.language_model.x',
    'model.layers.0.e_score_correction_bias',
    'e_score_correction_bias', 'e_score_correction_bias.extra',
    'e_score_correction_bias/e_score_correction_bias',
    'language_model.model.layers.0.e_score_correction_bias',
    'e_score_correction.bias', 'language_model.e_score_correction_bias.bias',
    'language_modelx.e_score_correction_bias',
    'unicode.语言.language_model.x', 'language_model.模型.0.weight',
    'language_model.e_score_correction_bias.e_score_correction_bias',
    'language_model.e_score_correction_bias_suffix',
    '.language_model.language_model.e_score_correction_bias',
]
for name in hand:
    add(name)

rng = random.Random(0xB13726)
parts = ['model', 'language_model', 'layers', '0', 'mlp', 'experts', 'weight',
         'e_score_correction_bias', 'e_score_correction.bias', 'language_modeling',
         'encoder', 'head', 'adapter', '语言模型', '', 'q_proj']
for seed in range(32):
    rng.seed(0xB13726 + seed)
    for index in range(40):
        length = rng.randrange(0, 11)
        name = '.'.join(rng.choice(parts) for _ in range(length))
        if rng.randrange(3) == 0:
            name += rng.choice(['e_score_correction_bias', '.weight', '.bias'])
        if rng.randrange(3) == 0:
            name = name.replace('model', 'language_model.model')
        add(name)

out = Path(sys.argv[1])
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} base tensor-filter cases from b13726 source')
