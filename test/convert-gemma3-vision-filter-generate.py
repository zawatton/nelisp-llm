#!/usr/bin/env python3
"""Execute b13726 Gemma3VisionModel.filter_tensors on generated names.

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
mmproj = next(n for n in base_tree.body if isinstance(n, ast.ClassDef) and n.name == 'MmprojModel')
vision = next(n for n in gemma_tree.body if isinstance(n, ast.ClassDef)
              and n.name == 'Gemma3VisionModel')
base_filter = next(n for n in base.body if isinstance(n, ast.FunctionDef)
                   and n.name == 'filter_tensors')
mmproj_filter = next(n for n in mmproj.body if isinstance(n, ast.FunctionDef)
                     and n.name == 'filter_tensors')
vision_filter = next(n for n in vision.body if isinstance(n, ast.FunctionDef)
                     and n.name == 'filter_tensors')
for method in (base_filter, mmproj_filter, vision_filter):
    for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
        arg.annotation = None
    method.returns = None
base_node = ast.ClassDef(name='ModelBase', bases=[], keywords=[],
                         body=[base_filter], decorator_list=[])
mmproj_node = ast.ClassDef(name='MmprojModel', bases=[ast.Name(id='ModelBase', ctx=ast.Load())],
                           keywords=[], body=[mmproj_filter], decorator_list=[])
vision_node = ast.ClassDef(name='Gemma3VisionModel',
                           bases=[ast.Name(id='MmprojModel', ctx=ast.Load())],
                           keywords=[], body=[vision_filter], decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(
    body=[base_node, mmproj_node, vision_node], type_ignores=[])),
    str(conversion / 'gemma.py'), 'exec'), scope)

def execute(name):
    result = scope['Gemma3VisionModel'].filter_tensors((name, None))
    return None if result is None else result[0]

cases = []
hand = ['multi_modal_projector.x_weight', 'multimodal_projector.x_weight',
        'vision_tower.x_weight', 'vision_model.x_weight',
        'vision_model.head.x_weight', 'vision_model.headish.x_weight',
        'model.vision_model.x_weight', 'language_model.vision_model.x_weight',
        'multi_modal_projector.x_weight_weight', 'xmulti_modal_projector.x_weight',
        'vision_model.head.weight', 'MULTI_modal_projector.x_weight', '', 'weight']
for name in hand:
    cases.append({'name': name, 'expected': execute(name)})
for seed in range(128):
    rng = random.Random(0xB13726 + seed)
    for index in range(16):
        prefix = rng.choice(['multi_modal_projector.', 'multimodal_projector.',
                             'vision_tower.', 'vision_model.', 'other.',
                             'wrap.vision_model.head.', 'language_model.'])
        stem = rng.choice(['x_weight', 'linear_weight', 'head.weight',
                           'vision_model.head.weight', 'foo_weight_bar_weight',
                           'e_score_correction_bias', '深度_weight'])
        name = prefix + stem
        if rng.random() < .25:
            name = rng.choice(['model.', 'wrapper.', '']) + name
        cases.append({'name': name, 'expected': execute(name)})

Path(sys.argv[1]).write_text(json.dumps(cases, ensure_ascii=True), encoding='utf-8')
print(f'generated {len(cases)} Gemma3 vision filter cases from b13726 source')
