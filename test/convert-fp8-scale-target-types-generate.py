#!/usr/bin/env python3
"""Extract b13726 FP8 scale-preservation target-type allowlist."""
import ast
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/base.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
base = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'ModelBase')
method = next(node for node in base.body if isinstance(node, ast.FunctionDef)
              and node.name == '_prepare_fp8_e4m3_tensors')
assignment = next(node for node in ast.walk(method)
                  if isinstance(node, ast.Assign) and any(
                      isinstance(target, ast.Name) and target.id == 'scale_types'
                      for target in node.targets))
supported = sorted({node.attr for node in ast.walk(assignment.value)
                    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Attribute)
                    and isinstance(node.value.value, ast.Name) and node.value.value.id == 'gguf'
                    and node.value.attr == 'MODEL_TENSOR'})

cases = []


def add(label, types):
    expected = bool(types) and all(value in supported for value in types)
    cases.append({'label': label, 'types': types, 'expected': expected})


for type_name in supported:
    add(f'allowed-{type_name}', [type_name])
add('entire-allowlist', supported)
add('empty-set', [])
add('unmapped-target', [None])
add('known-and-unmapped', [supported[0], None])
add('known-and-unknown', [supported[-1], 'EXPERIMENTAL_TYPE'])

rng = random.Random(572933)
unknown = ['TOKEN_EMBD', 'PER_LAYER_TOKEN_EMBD', 'VISION_PROJ', 'NORM', 'EXPERIMENTAL_TYPE']
for index in range(512):
    length = rng.randrange(0, 6)
    values = [rng.choice(supported + unknown + [None]) for _ in range(length)]
    if rng.random() < 0.22 and values:
        values[rng.randrange(len(values))] = rng.choice(unknown)
    add(f'seed-{index}', values)

Path(sys.argv[1]).write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} FP8 scale-target type cases from b13726 source')
