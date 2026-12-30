#!/usr/bin/env python3
"""Execute b13726 GemmaModel.filter_tensors for source-derived cases.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

root = Path('/tmp/llama-ref/src/conversion')
base_tree = ast.parse((root / 'base.py').read_text(encoding='utf-8'))
gemma_tree = ast.parse((root / 'gemma.py').read_text(encoding='utf-8'))
base = next(n for n in base_tree.body if isinstance(n, ast.ClassDef) and n.name == 'ModelBase')
gemma = next(n for n in gemma_tree.body if isinstance(n, ast.ClassDef) and n.name == 'GemmaModel')
base_method = next(n for n in base.body if isinstance(n, ast.FunctionDef)
                   and n.name == 'filter_tensors')
gemma_method = next(n for n in gemma.body if isinstance(n, ast.FunctionDef)
                    and n.name == 'filter_tensors')
for method in (base_method, gemma_method):
    for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
        arg.annotation = None
    method.returns = None
base_node = ast.ClassDef(name='ModelBase', bases=[], keywords=[], body=[base_method],
                         decorator_list=[])
text_node = ast.ClassDef(name='TextModel', bases=[ast.Name(id='ModelBase', ctx=ast.Load())],
                         keywords=[], body=[ast.Pass()], decorator_list=[])
gemma_node = ast.ClassDef(name='GemmaModel', bases=[ast.Name(id='TextModel', ctx=ast.Load())],
                          keywords=[], body=[gemma_method], decorator_list=[])
scope = {'logger': type('Logger', (), {'debug': staticmethod(lambda *_: None)})}
module = ast.Module(body=[base_node, text_node, gemma_node], type_ignores=[])
exec(compile(ast.fix_missing_locations(module), str(root / 'gemma.py'), 'exec'), scope)

def execute(name):
    sentinel = object()
    result = scope['GemmaModel'].filter_tensors((name, sentinel))
    if result is None: return {'keep': False}
    return {'keep': result[1] is sentinel, 'name': result[0]}

cases = []
def add(name): cases.append({'name': name, 'expected': execute(name)})

for name in [
    '', 'lm_head.weight', 'LM_HEAD.WEIGHT', 'x.lm_head.weight',
    'language_model.lm_head.weight', 'model.lm_head.weight',
    'model.layers.0.weight', 'language_model.model.layers.0.weight',
    'e_score_correction_bias', 'model.layers.0.e_score_correction_bias',
    'language_model.e_score_correction_bias',
]: add(name)

rng = random.Random(0xB13726)
parts = ['lm_head', 'weight', 'model', 'language_model', 'layers', '0',
         'e_score_correction_bias', 'e_score_correction.bias', 'attn', 'mlp',
         'encoder', 'head', 'adapter', '语言模型', '']
for seed in range(32):
    rng.seed(0xB13726 + seed)
    for index in range(40):
        name = '.'.join(rng.choice(parts) for _ in range(rng.randrange(0, 12)))
        if rng.randrange(4) == 0: name += rng.choice(['lm_head.weight', '.weight', '.bias'])
        if rng.randrange(3) == 0: name = name.replace('model', 'language_model.model')
        add(name)

out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} Gemma filter cases from b13726 source')
