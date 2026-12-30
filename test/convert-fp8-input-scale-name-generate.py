#!/usr/bin/env python3
"""Extract and run b13726 FP8 input-scale candidate resolution."""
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
weight_prefix = next(node for node in ast.walk(method)
                     if isinstance(node, ast.Assign) and any(
                         isinstance(target, ast.Name) and target.id == 'weight_prefix'
                         for target in node.targets))
input_name = next(node for node in ast.walk(method)
                  if isinstance(node, ast.Assign) and any(
                      isinstance(target, ast.Name) and target.id == 'input_scale_name'
                      for target in node.targets))
fn = ast.FunctionDef(name='resolve',
    args=ast.arguments(posonlyargs=[], args=[ast.arg(arg='self'), ast.arg(arg='weight_name')],
                       kwonlyargs=[], kw_defaults=[], defaults=[]),
    body=[weight_prefix, input_name, ast.Return(value=ast.Name(id='input_scale_name', ctx=ast.Load()))],
    decorator_list=[], returns=None)
klass = ast.ClassDef(name='Reference', bases=[], keywords=[], body=[fn], decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[klass], type_ignores=[])), str(source), 'exec'), scope)
Reference = scope['Reference']


def run(weight, names):
    model = Reference()
    model.model_tensors = {name: None for name in names}
    return model.resolve(weight)


cases = []
suffixes = ['.input_scale', '.activation_scale', '_activation_scale', '.qscale_act']


def add(label, weight, names):
    cases.append({'label': label, 'weight': weight, 'names': names,
                  'expected': run(weight, names)})


prefix = 'model.layers.1.self_attn.q_proj'
for index, suffix in enumerate(suffixes):
    add(f'only-{suffix}', prefix + '.weight', [prefix + suffix])
add('first-of-all-candidates', prefix + '.weight', [prefix + suffix for suffix in reversed(suffixes)])
add('no-candidate', prefix + '.weight', [prefix + '.weight_scale', prefix + '.scale'])
add('weight-without-suffix', prefix, [prefix + '.input_scale'])
add('other-candidate-with-weight-suffix', prefix + '.bias', [prefix + '.bias.input_scale'])

rng = random.Random(702176)
for index in range(512):
    prefix = f'model.layers.{rng.randrange(0, 80)}.{rng.choice(["attn", "mlp", "experts.3.gate_proj"])}'
    weight = prefix + rng.choice(['.weight', '.bias', ''])
    present = rng.randrange(0, 5)
    names = [prefix + suffix for suffix in rng.sample(suffixes, present)]
    names += [prefix + rng.choice(['.scale', '.weight_scale', '.k_scale', '.v_scale'])
              for _ in range(rng.randrange(0, 4))]
    rng.shuffle(names)
    add(f'seed-{index}', weight, names)

Path(sys.argv[1]).write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} FP8 input-scale name cases from b13726 source')
