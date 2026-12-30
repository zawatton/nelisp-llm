#!/usr/bin/env python3
"""Reference harness for llama.cpp b13726 ModelBase.filter_tensors.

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
method = next(n for n in base.body if isinstance(n, ast.FunctionDef) and n.name == 'filter_tensors')
method.decorator_list = []
for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    arg.annotation = None
method.returns = None
namespace = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])), str(source), 'exec'), namespace)
reference = namespace['filter_tensors']

def run(name):
    marker = object()
    result = reference(None, (name, marker))
    assert result is not None and result[1] is marker
    return result[0]

names = [
    '', 'weight', 'language_model.', 'language_model.weight',
    'model.language_model.layers.0.weight',
    'e_score_correction_bias', 'model.layers.0.e_score_correction_bias',
    'language_model.layers.0.e_score_correction_bias',
    'e_score_correction_bias.e_score_correction_bias',
    'language_model.e_score_correction_bias.language_model.',
    'language_model.language_model.', 'not_language_model.weight',
    'é.language_model.e_score_correction_bias', 'e_score_correction_bias_suffix',
    'e_score_correction_bias/e_score_correction_bias',
]
cases = [{'name': name, 'expected': run(name)} for name in names]
for seed in (91831, 720119, 431707, 569053, 214751, 889193):
    rng = random.Random(seed)
    atoms = ['weight', 'language_model.', 'e_score_correction_bias', 'x', '.', 'model.',
             'layers.0.', 'not_language_model', 'é', '/']
    for number in range(128):
        name = ''.join(rng.choice(atoms) for _ in range(rng.randrange(0, 15)))
        cases.append({'name': name, 'expected': run(name)})
Path(sys.argv[1]).write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} ModelBase.filter_tensors cases from b13726')
