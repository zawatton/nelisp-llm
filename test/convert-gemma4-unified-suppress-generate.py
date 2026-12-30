#!/usr/bin/env python3
"""Execute b13726 Gemma4UnifiedModel._get_suppress_tokens over JSON files.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import random
import sys
import tempfile
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/gemma.py')
tree = ast.parse(source.read_text(encoding='utf-8'))
klass = next(node for node in tree.body
             if isinstance(node, ast.ClassDef) and node.name == 'Gemma4UnifiedModel')
method = next(node for node in klass.body
              if isinstance(node, ast.FunctionDef) and node.name == '_get_suppress_tokens')
for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    arg.annotation = None
method.returns = None
stub = ast.parse('''
class Gemma4Model:
    pass
class Gemma4UnifiedModel(Gemma4Model):
    pass
''')
stub.body[1].body = [method]
scope = {'json': json}
exec(compile(ast.fix_missing_locations(stub), str(source), 'exec'), scope)

cases = [{'label': 'config-absent'},
         {'label': 'suppress-key-absent', 'config': {}},
         {'label': 'suppress-null', 'config': {'suppress_tokens': None}},
         {'label': 'suppress-empty', 'config': {'suppress_tokens': []}},
         {'label': 'suppress-single', 'config': {'suppress_tokens': [0]}},
         {'label': 'suppress-many', 'config': {'suppress_tokens': [1, 17, 255]}}]
for seed in range(64):
    rng = random.Random(0xB13726 + seed)
    for index in range(16):
        case = {'label': f'random-{seed}-{index}'}
        if rng.random() < .8:
            options = [{}, {'suppress_tokens': None}, {'suppress_tokens': []},
                       {'suppress_tokens': [rng.randrange(0, 200000)]},
                       {'suppress_tokens': [rng.randrange(0, 1000) for _ in range(rng.randrange(1, 8))]}]
            case['config'] = rng.choice(options)
        cases.append(case)

with tempfile.TemporaryDirectory() as directory:
    for index, case in enumerate(cases):
        model_dir = Path(directory) / str(index)
        model_dir.mkdir()
        if 'config' in case:
            (model_dir / 'generation_config.json').write_text(
                json.dumps(case['config']), encoding='utf-8')
            case['has_config'] = True
        else:
            case['has_config'] = False
        model = scope['Gemma4UnifiedModel']()
        model.dir_model = model_dir
        case['expected'] = model._get_suppress_tokens()
        if case['expected'] is None:
            case['expected'] = {'null': True}

Path(sys.argv[1]).write_text(json.dumps(cases), encoding='utf-8')
print(f'generated {len(cases)} Gemma4 Unified suppress-token cases from b13726')
