#!/usr/bin/env python3
"""Execute b13726 Gemma3NModel.filter_tensors on generated names.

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
text = next(n for n in base_tree.body if isinstance(n, ast.ClassDef) and n.name == 'TextModel')
gemma = next(n for n in gemma_tree.body if isinstance(n, ast.ClassDef)
             and n.name == 'Gemma3Model')
gemma3n = next(n for n in gemma_tree.body if isinstance(n, ast.ClassDef)
               and n.name == 'Gemma3NModel')
base_filter = next(n for n in base.body if isinstance(n, ast.FunctionDef)
                   and n.name == 'filter_tensors')
text_filter = next(n for n in text.body if isinstance(n, ast.FunctionDef)
                   and n.name == 'filter_tensors')
gemma3n_filter = next(n for n in gemma3n.body if isinstance(n, ast.FunctionDef)
                      and n.name == 'filter_tensors')
for method in (base_filter, text_filter, gemma3n_filter):
    for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
        arg.annotation = None
    method.returns = None
base_node = ast.ClassDef(name='ModelBase', bases=[], keywords=[],
                         body=[base_filter], decorator_list=[])
text_node = ast.ClassDef(name='TextModel', bases=[ast.Name(id='ModelBase', ctx=ast.Load())],
                         keywords=[], body=[text_filter], decorator_list=[])
gemma_node = ast.ClassDef(name='Gemma3Model', bases=[ast.Name(id='TextModel', ctx=ast.Load())],
                          keywords=[], body=[ast.Pass()], decorator_list=[])
gemma3n_node = ast.ClassDef(name='Gemma3NModel',
                            bases=[ast.Name(id='Gemma3Model', ctx=ast.Load())],
                            keywords=[], body=[gemma3n_filter], decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(
    body=[base_node, text_node, gemma_node, gemma3n_node], type_ignores=[])),
    str(conversion / 'gemma.py'), 'exec'), scope)

def execute(name):
    result = scope['Gemma3NModel'].filter_tensors((name, None))
    return None if result is None else result[0]

cases = []
hand = ['layer_scale', 'layer_scale.weight', 'layer.weight', 'model.layer_scale',
        'model.vision_model.patch_scale', 'language_model.layer_scale',
        'vision_model.head_scale', 'mlp_layer_scale', 'foo_scale_extra',
        'e_score_correction_bias_scale', 'audio_scale', 'model.language_model.x_scale']
for name in hand:
    cases.append({'name': name, 'expected': execute(name)})
for seed in range(128):
    rng = random.Random(0xB13726 + seed)
    for index in range(16):
        prefix = rng.choice(['model.', 'language_model.', 'vision_model.',
                             'projector.', 'audio.', 'mlp', ''])
        suffix = rng.choice(['_scale', '_scale.weight', '_weight', '.weight',
                             '.bias', '_scale.extra', 'e_score_correction_bias'])
        cases.append({'name': prefix + f'block.{seed}.{index}' + suffix,
                      'expected': execute(prefix + f'block.{seed}.{index}' + suffix)})

Path(sys.argv[1]).write_text(json.dumps(cases, ensure_ascii=True), encoding='utf-8')
print(f'generated {len(cases)} Gemma3n filter cases from b13726 source')
