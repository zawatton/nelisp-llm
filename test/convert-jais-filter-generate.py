#!/usr/bin/env python3
"""Execute b13726 JaisModel.filter_tensors for source-derived parity cases.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

root = Path('/tmp/llama-ref/src/conversion')
base_tree = ast.parse((root / 'base.py').read_text(encoding='utf-8'))
jais_tree = ast.parse((root / 'jais.py').read_text(encoding='utf-8'))
base_class = next(n for n in base_tree.body if isinstance(n, ast.ClassDef)
                  and n.name == 'ModelBase')
jais_class = next(n for n in jais_tree.body if isinstance(n, ast.ClassDef)
                  and n.name == 'JaisModel')
base_method = next(n for n in base_class.body if isinstance(n, ast.FunctionDef)
                   and n.name == 'filter_tensors')
jais_method = next(n for n in jais_class.body if isinstance(n, ast.FunctionDef)
                   and n.name == 'filter_tensors')
for method in (base_method, jais_method):
    for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
        arg.annotation = None
    method.returns = None
scope = {}
model_base = ast.ClassDef(name='ModelBase', bases=[], keywords=[], body=[base_method],
                          decorator_list=[])
text_model = ast.ClassDef(name='TextModel', bases=[ast.Name(id='ModelBase', ctx=ast.Load())],
                          keywords=[], body=[ast.Pass()], decorator_list=[])
jais_model = ast.ClassDef(name='JaisModel', bases=[ast.Name(id='TextModel', ctx=ast.Load())],
                          keywords=[], body=[jais_method], decorator_list=[])
module = ast.Module(body=[model_base, text_model, jais_model], type_ignores=[])
exec(compile(ast.fix_missing_locations(module), str(root / 'jais.py'), 'exec'), scope)

def execute(name):
    sentinel = object()
    result = scope['JaisModel'].filter_tensors((name, sentinel))
    if result is None:
        return {'keep': False}
    return {'keep': result[1] is sentinel, 'name': result[0]}

cases = []
def add(name): cases.append({'name': name, 'expected': execute(name)})

for name in [
    '', 'model.layers.0.attn.bias', 'model.layers.0.attn.bias.extra',
    'model.layers.0.self_attn.attn.bias', 'model.layers.0.attn.bias_suffix',
    'model.layers.0.attn.bias.weight', 'x.attn.bias', '.attn.bias',
    'language_model.layers.0.attn.bias', 'language_model.layers.0.weight',
    'language_model.model.layers.0.e_score_correction_bias',
    'e_score_correction_bias', 'e_score_correction_bias_suffix',
    'language_model.language_model.x', 'prefix.language_model.x',
    'unicode.语言.language_model.attn.bias',
]: add(name)

rng = random.Random(0xB13726)
parts = ['model', 'language_model', 'layers', '0', 'attn', 'bias', 'weight',
         'self_attn', 'e_score_correction_bias', 'e_score_correction.bias',
         'encoder', 'head', 'adapter', '语言模型', '']
for seed in range(32):
    rng.seed(0xB13726 + seed)
    for index in range(40):
        name = '.'.join(rng.choice(parts) for _ in range(rng.randrange(0, 12)))
        if rng.randrange(3) == 0:
            name += rng.choice(['.attn.bias', '.attn.bias.extra', '.weight'])
        add(name)

out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} Jais filter cases from b13726 source')
