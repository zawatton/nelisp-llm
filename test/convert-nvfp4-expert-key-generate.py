#!/usr/bin/env python3
"""Derive NVFP4 expert name parsing cases from b13726 source."""
import ast
import json
import random
import re
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/base.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
klass = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'ModelBase')
method = next(node for node in klass.body if isinstance(node, ast.FunctionDef) and node.name == '_generate_nvfp4_tensors')
strings = [node.value for node in ast.walk(method)
           if isinstance(node, ast.Constant) and isinstance(node.value, str)]
expert_pattern = next(value for value in strings if value.startswith(r'\.experts\.') and 'gate_proj' in value)
layer_pattern = next(value for value in strings if value.startswith(r'\.layers\.'))
aliases = next(ast.literal_eval(node) for node in ast.walk(method)
               if isinstance(node, ast.Dict) and
               {key.value for key in node.keys if isinstance(key, ast.Constant)} >= {'w1', 'w2', 'w3'})


def reference(name):
    match = re.search(expert_pattern, name)
    if not match:
        return None
    layer = re.search(layer_pattern, name)
    projection = aliases.get(match.group(2), match.group(2))
    return [int(layer.group(1)) if layer else 0, projection, int(match.group(1))]


cases = []


def add(label, name):
    cases.append({'label': label, 'name': name, 'expected': reference(name)})


for proj in ['gate_proj', 'up_proj', 'down_proj', 'w1', 'w2', 'w3', 'other']:
    add(f'layered-{proj}', f'model.layers.17.mlp.experts.4.{proj}.weight')
    add(f'no-layer-{proj}', f'model.mlp.experts.12.{proj}.weight')
add('suffix-after-weight', 'model.layers.2.mlp.experts.1.gate_proj.weight.extra')
add('leading-prefix', 'prefix.model.layers.9.mlp.experts.3.w2.weight')
add('embedded-layer', 'x.layers.6.y.experts.8.up_proj.weight')

rng = random.Random(560431)
for index in range(512):
    layer = rng.randrange(0, 300)
    expert = rng.randrange(0, 1024)
    proj = rng.choice(['gate_proj', 'up_proj', 'down_proj', 'w1', 'w2', 'w3', 'query', 'down_proj.extra'])
    prefix = rng.choice(['model.layers.', 'layers.', 'x.layers.', 'model.block.'])
    middle = rng.choice(['.mlp.experts.', '.experts.', '.ffn.experts.', '.mlp.shared_experts.'])
    suffix = rng.choice(['.weight', '.weight_scale', '.weight.bias', '.weight.extra'])
    if prefix.endswith('layers.'):
        name = f'{prefix}{layer}{middle}{expert}.{proj}{suffix}'
    else:
        name = f'{prefix}{layer}{middle}{expert}.{proj}{suffix}'
    add(f'seed-{index}', name)

Path(sys.argv[1]).write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} expert-key cases from b13726 source regex and aliases')
