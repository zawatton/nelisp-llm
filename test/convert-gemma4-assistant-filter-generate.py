#!/usr/bin/env python3
"""Execute b13726 Gemma4AssistantModel.filter_tensors on varied names.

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

def cls(tree, name):
    return next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name)

def method(node, name):
    fn = next(item for item in node.body if isinstance(item, ast.FunctionDef) and item.name == name)
    for arg in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs): arg.annotation = None
    fn.returns = None
    return fn

base_filter = method(cls(base_tree, 'ModelBase'), 'filter_tensors')
text_filter = method(cls(base_tree, 'TextModel'), 'filter_tensors')
gemma4_filter = method(cls(gemma_tree, 'Gemma4Model'), 'filter_tensors')
assistant_filter = method(cls(gemma_tree, 'Gemma4AssistantModel'), 'filter_tensors')
tree = ast.parse('''
class ModelBase:
    pass
class TextModel(ModelBase):
    pass
class Gemma3Model(TextModel):
    pass
class Gemma4Model(Gemma3Model):
    pass
class Gemma4AssistantModel(Gemma4Model):
    pass
''')
tree.body[0].body = [base_filter]
tree.body[1].body = [text_filter]
tree.body[3].body = [gemma4_filter]
tree.body[4].body = [assistant_filter]
scope = {'logger': type('Logger', (), {'debug': staticmethod(lambda *_: None)})}
exec(compile(ast.fix_missing_locations(tree), str(conversion / 'gemma.py'), 'exec'), scope)

def execute(name):
    result = scope['Gemma4AssistantModel'].filter_tensors((name, None))
    return None if result is None else result[0]

names = ['masked_embedding.weight', 'model.masked_embedding',
         'model.language_model.experts.0.gate_proj', 'x.experts.0.weight',
         'x.experts.1.layer_scalar', 'model.layers.0.attn.per_dim_scale',
         'model.visual.masked_embedding', 'ordinary.weight']
cases = [{'label': f'hand-{index}', 'name': name, 'expected': execute(name)}
         for index, name in enumerate(names)]
prefixes = ['', 'model.', 'language_model.', 'model.language_model.']
middle = ['masked_embedding', 'layers.0.experts.0.gate_proj', 'visual.masked_embedding',
          'layers.2.per_dim_scale', 'layers.3.layer_scalar', 'layers.1.router']
suffixes = ['', '.weight', '.weight_scale', '.input_scale', '.bias']
for seed in range(64):
    rng = random.Random(0xB13726 + seed)
    for index in range(16):
        name = rng.choice(prefixes) + rng.choice(middle) + rng.choice(suffixes)
        cases.append({'label': f'random-{seed}-{index}', 'name': name,
                      'expected': execute(name)})
Path(sys.argv[1]).write_text(json.dumps(cases), encoding='utf-8')
print(f'generated {len(cases)} Gemma4 Assistant filter cases from b13726')
