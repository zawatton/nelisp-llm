#!/usr/bin/env python3
"""Execute b13726 Gemma3NModel.norm_shift on generated names.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/gemma.py')
tree = ast.parse(source.read_text(encoding='utf-8'))
gemma3n = next(n for n in tree.body if isinstance(n, ast.ClassDef)
               and n.name == 'Gemma3NModel')
method = next(n for n in gemma3n.body if isinstance(n, ast.FunctionDef)
              and n.name == 'norm_shift')
method.decorator_list = []
for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    arg.annotation = None
method.returns = None
node = ast.ClassDef(name='Gemma3NModel', bases=[], keywords=[],
                    body=[method], decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])),
             str(source), 'exec'), scope)
cases = []
names = ['', 'norm.weight', 'soft_emb_norm.weight', 'model.layers.0.norm.weight',
         'model.embed_tokens.weight', None, 0, 'arbitrary']
for name in names:
    cases.append({'name': name, 'expected': scope['Gemma3NModel']().norm_shift(name)})
for seed in range(64):
    rng = random.Random(0xB13726 + seed)
    for index in range(16):
        name = rng.choice(names + [f'model.layers.{seed}.{index}.norm.weight',
                                   f'vision_{seed}/projection_{index}'])
        cases.append({'name': name, 'expected': scope['Gemma3NModel']().norm_shift(name)})
Path(sys.argv[1]).write_text(json.dumps(cases), encoding='utf-8')
print(f'generated {len(cases)} Gemma3n norm-shift cases from b13726 source')
