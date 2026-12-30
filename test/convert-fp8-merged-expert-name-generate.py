#!/usr/bin/env python3
"""Extract the b13726 FP8 expert-name regex substitution."""
import ast
import json
import random
import re
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/base.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
base = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'ModelBase')
method = next(node for node in base.body if isinstance(node, ast.FunctionDef)
              and node.name == '_prepare_fp8_e4m3_tensors')
strings = [node.value for node in ast.walk(method)
           if isinstance(node, ast.Constant) and isinstance(node.value, str)]
pattern = next(value for value in strings if value.startswith(r'(\.[^.]*experts)'))
replacement = next(value for value in strings if value == r'\1.')


def reference(name):
    return re.sub(pattern, replacement, name)


cases = []


def add(label, name):
    cases.append({'label': label, 'name': name, 'expected': reference(name)})


add('canonical-expert', 'model.layers.0.mlp.experts.7.gate_proj.weight')
add('shared-expert', 'model.layers.3.mlp.shared_experts.1.up_proj.weight')
add('expert-in-module-name', 'model.layers.2.mlp.foo_experts.21.down_proj.weight')
add('no-expert-id', 'model.layers.5.mlp.experts.gate_proj.weight')
add('no-expert-path', 'model.layers.1.mlp.gate_proj.weight')
add('two-expert-paths', 'model.layers.0.a.experts.2.x.shared_experts.4.weight')
add('non-numeric-id', 'model.layers.0.mlp.experts.x.gate_proj.weight')
add('numeric-prefix-needs-period', 'model.layers.0.mlp.experts.2x.gate_proj.weight')
add('large-expert-id', 'model.layers.99.mlp.experts.999999.proj.weight')

rng = random.Random(344920)
for index in range(512):
    name = f'model.layers.{rng.randrange(0, 128)}.mlp.'
    for _ in range(rng.randrange(1, 4)):
        component = rng.choice(['experts', 'shared_experts', 'foo_experts', 'expert', 'experts_cache'])
        if rng.random() < 0.7:
            component += f'.{rng.randrange(0, 500)}'
        else:
            component += f'.{rng.choice(["x", "", "1a"])}'
        name += component + '.' + rng.choice(['gate', 'proj', 'block']) + '.'
    name += rng.choice(['weight', 'bias', 'weight_scale'])
    add(f'seed-{index}', name)

Path(sys.argv[1]).write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} FP8 merged expert-name cases from b13726 source regex')
