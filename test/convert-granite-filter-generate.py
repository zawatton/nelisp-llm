#!/usr/bin/env python3
"""Execute b13726 GraniteModel.filter_tensors on reference-derived names.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

root = Path('/tmp/llama-ref/src')

def method(path, class_name, method_name):
    tree = ast.parse(path.read_text(encoding='utf-8'))
    klass = next(node for node in tree.body
                 if isinstance(node, ast.ClassDef) and node.name == class_name)
    found = next(node for node in klass.body
                 if isinstance(node, ast.FunctionDef) and node.name == method_name)
    for arg in (*found.args.posonlyargs, *found.args.args, *found.args.kwonlyargs):
        arg.annotation = None
    found.returns = None
    return found

granite = method(root / 'conversion/granite.py', 'GraniteModel', 'filter_tensors')
granite_swa = method(root / 'conversion/granite.py', 'GraniteSWAModel', 'filter_tensors')
granite4_vision = method(root / 'conversion/granite.py', 'Granite4VisionMmprojModel', 'filter_tensors')
llama = method(root / 'conversion/llama.py', 'LlamaModel', 'filter_tensors')
base = method(root / 'conversion/base.py', 'ModelBase', 'filter_tensors')
mmproj = method(root / 'conversion/base.py', 'MmprojModel', 'filter_tensors')
stub = ast.parse('''
class ModelBase:
    pass
class LlamaModel(ModelBase):
    pass
class GraniteModel(LlamaModel):
    pass
class GraniteSWAModel(GraniteModel):
    pass
class MmprojModel(ModelBase):
    pass
class Granite4VisionMmprojModel(MmprojModel):
    pass
''')
stub.body[0].body = [base]
stub.body[1].body = [llama]
stub.body[2].body = [granite]
stub.body[3].body = [granite_swa]
stub.body[4].body = [mmproj]
stub.body[5].body = [granite4_vision]
scope = {}
exec(compile(ast.fix_missing_locations(stub), str(root / 'conversion/granite.py'), 'exec'), scope)

def execute(name):
    result = scope['GraniteModel'].filter_tensors((name, lambda: None))
    return {'kept': result is not None,
            'name': result[0] if result is not None else None}

def execute_swa(name):
    result = scope['GraniteSWAModel'].filter_tensors((name, lambda: None))
    return {'kept': result is not None,
            'name': result[0] if result is not None else None}

def execute_vision(name):
    result = scope['Granite4VisionMmprojModel'].filter_tensors((name, lambda: None))
    return {'kept': result is not None,
            'name': result[0] if result is not None else None}

cases = [
    'encoder.layers.0.weight',
    'model.encoder.weight',
    'model.vision.image_proj.weight',
    'model.layerwise_projectors.0.weight',
    'model.spatial_projectors.0.weight',
    'model.layers.0.self_attn.q_proj.weight',
    'text_model.model.layers.0.weight',
    'language_model.model.layers.0.weight',
    'text_model.language_model.layers.0.e_score_correction_bias',
    'text_model.e_score_correction_bias.extra',
    'text_model.text_model.layers.0.weight',
    'prefix.image_suffix.weight',
    'model.layers.0.attention.sinks',
    'encoder.layers.0.sinks',
    'text_model.model.layers.1.attention.sinks',
    'model.layerwise_projectors.0.sinks',
    'vision_model.head.weight',
    'lm_head.weight',
    'model.language_model.embed_tokens.weight',
    'model.vision_model.encoder.weight',
]

for seed in range(64):
    rng = random.Random(0xB13726 + seed)
    middle = rng.choice(['layers.0', 'encoder.layers.1', 'vision.image_proj',
                         'layerwise_projectors.0', 'spatial_projectors.2',
                         'layers.3.e_score_correction_bias'])
    prefixes = rng.choice(['', 'text_model.', 'language_model.',
                           'text_model.language_model.', 'language_model.text_model.'])
    suffix = rng.choice(['.weight', '.bias', '', '.e_score_correction_bias'])
    cases.append(f'{prefixes}model.{middle}{suffix}')

out = []
for index, name in enumerate(cases):
    out.append({'label': f'hand-{index}' if index < 12 else f'random-{index - 12}',
                'name': name, 'expected': execute(name),
                'swa_expected': execute_swa(name),
                'vision_expected': execute_vision(name)})
path = Path(sys.argv[1])
path.write_text(json.dumps(out, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(out)} Granite filter cases from b13726 source')
