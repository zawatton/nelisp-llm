#!/usr/bin/env python3
"""Execute b13726 Gemma4Model.filter_tensors on generated names.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

conversion = Path('/tmp/llama-ref/src/conversion')
base_tree = ast.parse((conversion / 'base.py').read_text(encoding='utf-8'))
gemma_tree = ast.parse((conversion / 'gemma.py').read_text(encoding='utf-8'))
base = next(n for n in base_tree.body if isinstance(n, ast.ClassDef) and n.name == 'ModelBase')
gemma4 = next(n for n in gemma_tree.body if isinstance(n, ast.ClassDef) and n.name == 'Gemma4Model')
base_filter = next(n for n in base.body if isinstance(n, ast.FunctionDef) and n.name == 'filter_tensors')
method = next(n for n in gemma4.body if isinstance(n, ast.FunctionDef) and n.name == 'filter_tensors')
for fn in (base_filter, method):
    for arg in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs): arg.annotation = None
    fn.returns = None
classes = ast.parse('''
class ModelBase:
    pass
class TextModel(ModelBase):
    pass
class Gemma3Model(TextModel):
    pass
class Gemma4Model(Gemma3Model):
    pass
''')
classes.body[0].body = [base_filter]
classes.body[-1].body = [method]
scope = {}
exec(compile(ast.fix_missing_locations(classes), str(conversion / 'gemma.py'), 'exec'), scope)
names = ['a.per_dim_scale', 'a.layer_scalar', 'a.per_dim_scale.weight',
         'a.experts.0.gate_proj', 'a.experts.0.gate_proj.weight',
         'a.experts.0.gate_proj.weight_scale', 'a.experts.0.gate_proj.weight_scale_2',
         'a.experts.0.gate_proj.input_scale', 'language_model.x.experts.0.proj',
         'language_model.x.per_dim_scale', 'x.e_score_correction_bias']
cases = []
for name in names:
    result = scope['Gemma4Model'].filter_tensors((name, None))
    cases.append({'name': name, 'expected': None if result is None else result[0]})
for seed in range(64):
    rng = random.Random(0xB13726 + seed)
    for index in range(16):
        name = rng.choice(['x.per_dim_scale', 'x.layer_scalar', 'x.experts.1.0.weight',
                           'x.experts.2.bias', 'x.experts.3.input_scale',
                           'language_model.block.experts.0.foo', f'random.{seed}.{index}'])
        result = scope['Gemma4Model'].filter_tensors((name, None))
        cases.append({'name': name, 'expected': None if result is None else result[0]})
Path(sys.argv[1]).write_text(json.dumps(cases), encoding='utf-8')
print(f'generated {len(cases)} Gemma4 filter cases from b13726 source')
