#!/usr/bin/env python3
"""Execute b13726's FP8 output scale-name replacements."""
import ast
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/base.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
klass = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ModelBase')
prepare = next(n for n in klass.body if isinstance(n, ast.FunctionDef)
               and n.name == '_prepare_fp8_e4m3_tensors')
replacements = {}
for node in ast.walk(prepare):
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name) and node.func.value.id == 'new_name'
            and node.func.attr == 'replace' and len(node.args) == 2
            and ast.literal_eval(node.args[0]) == '.weight'):
        suffix = ast.literal_eval(node.args[1])
        if suffix in ('.scale', '.input_scale'):
            replacements[suffix] = node

compiled = {}
for suffix, expression in replacements.items():
    method = ast.FunctionDef(name='run', args=ast.arguments(posonlyargs=[], args=[
        ast.arg(arg='new_name')], kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=[ast.Return(expression)], decorator_list=[])
    scope = {}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
                  str(source), 'exec'), scope)
    compiled[suffix] = scope['run']

cases = []
def add(label, new_name, suffix):
    cases.append({'name': label, 'new_name': new_name, 'suffix': suffix,
                  'expected': compiled[suffix](new_name)})

for suffix in ('.scale', '.input_scale'):
    add(f'normal-{suffix}', 'blk.0.attn_q.weight', suffix)
    add(f'no-weight-{suffix}', 'blk.0.attn_q.bias', suffix)
    add(f'repeated-weight-{suffix}', 'outer.weight.inner.weight', suffix)
    add(f'weight-substring-{suffix}', 'weight.x.weighty.weight', suffix)
    add(f'empty-{suffix}', '', suffix)

for seed in (716491, 920411, 114337):
    rng = random.Random(seed)
    for index in range(128):
        parts = [rng.choice(['model', 'layers', 'weight', 'proj', 'dense', 'input_scale',
                             'équipement', '']) for _ in range(rng.randrange(0, 9))]
        name = '.'.join(parts)
        if seed % 2 == 0 and index % 3 == 0:
            name += '.weight.layer.weight'
        add(f'seed-{seed}-{index}', name, rng.choice(('.scale', '.input_scale')))

Path(sys.argv[1]).write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} FP8 output-scale name cases from b13726 source')
