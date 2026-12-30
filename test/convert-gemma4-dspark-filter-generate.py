#!/usr/bin/env python3
"""Execute b13726 Gemma4DSparkModel.filter_tensors over varied names.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

conversion = Path('/tmp/llama-ref/src/conversion')
base_tree = ast.parse((conversion / 'base.py').read_text(encoding='utf-8'))
qwen_tree = ast.parse((conversion / 'qwen.py').read_text(encoding='utf-8'))
gemma_tree = ast.parse((conversion / 'gemma.py').read_text(encoding='utf-8'))

def cls(tree, name):
    return next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name)

def method(node, name):
    fn = next(item for item in node.body if isinstance(item, ast.FunctionDef) and item.name == name)
    for arg in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs):
        arg.annotation = None
    fn.returns = None
    return fn

base_filter = method(cls(base_tree, 'ModelBase'), 'filter_tensors')
text_filter = method(cls(base_tree, 'TextModel'), 'filter_tensors')
dflash_filter = method(cls(qwen_tree, 'DFlashModel'), 'filter_tensors')
dspark_filter = method(cls(gemma_tree, 'Gemma4DSparkModel'), 'filter_tensors')
tree = ast.parse('''
class ModelBase:
    pass
class TextModel(ModelBase):
    pass
class Qwen2Model(TextModel):
    pass
class Qwen3Model(Qwen2Model):
    pass
class DFlashModel(Qwen3Model):
    pass
class Gemma4DSparkModel(DFlashModel):
    pass
''')
tree.body[0].body = [base_filter]
tree.body[1].body = [text_filter]
tree.body[4].body = [dflash_filter]
tree.body[5].body = [dspark_filter]
scope = {}
exec(compile(ast.fix_missing_locations(tree), str(conversion / 'gemma.py'), 'exec'), scope)

def run(name):
    result = scope['Gemma4DSparkModel'].filter_tensors((name, None))
    return None if result is None else result[0]

names = [
    'layers.0.self_attn.q_proj.weight', 'model.layers.0.self_attn.q_proj.weight',
    'model.layers.0.self_attn.sink', 'model.layers.0.self_attn.sink.weight',
    'layers.0.mlp.layer_scalar', 'model.layers.0.mlp.layer_scalar.weight',
    'confidence_proj.weight', 'model.confidence_proj.bias',
    'model.confidence_head.proj.weight', 'model.vision_tower.weight',
    'model.embed_tokens.weight', 'model.language_model.block.weight',
]
cases = [{'name': name, 'expected': run(name)} for name in names]
prefixes = ['model.', '', 'language_model.', 'model.language_model.']
suffixes = ['.weight', '.bias', '.layer_scalar', '.sink', '.sink.weight', '.q_proj.weight']
middles = ['layers.0.attn', 'layers.1.self_attn', 'confidence_proj', 'vision_tower',
           'audio.encoder', 'patch_embedding', 'layers.3.mlp']
for seed in range(64):
    rng = random.Random(0xD5A4C + seed)
    for index in range(16):
        name = rng.choice(prefixes) + rng.choice(middles) + rng.choice(suffixes)
        cases.append({'name': name, 'expected': run(name), 'label': f'random-{seed}-{index}'})
Path(sys.argv[1]).write_text(json.dumps(cases), encoding='utf-8')
print(f'generated {len(cases)} Gemma4 DSpark filter cases from b13726')
