#!/usr/bin/env python3
"""Extract b13726's FP8 input-scale scalar validation branch."""
import ast
import json
import math
import random
import sys
from pathlib import Path
from types import SimpleNamespace

source = Path('/tmp/llama-ref/src/conversion/base.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
base = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'ModelBase')
method = next(node for node in base.body if isinstance(node, ast.FunctionDef)
              and node.name == '_prepare_fp8_e4m3_tensors')
branch = next(node for node in ast.walk(method)
              if isinstance(node, ast.If) and any(
                  isinstance(child, ast.Call) and isinstance(child.func, ast.Name)
                  and child.func.id == 'prod' for child in ast.walk(node.test))
              and any(isinstance(child, ast.Raise) for child in ast.walk(node)))
fn = ast.FunctionDef(name='check',
    args=ast.arguments(posonlyargs=[], args=[ast.arg(arg='self'), ast.arg(arg='input_scale_name'),
                                              ast.arg(arg='input_scale')],
                       kwonlyargs=[], kw_defaults=[], defaults=[]),
    body=[branch, ast.Return(value=ast.Constant(value=None))], decorator_list=[], returns=None)
klass = ast.ClassDef(name='Reference', bases=[], keywords=[], body=[fn], decorator_list=[])
scope = {'prod': math.prod}
exec(compile(ast.fix_missing_locations(ast.Module(body=[klass], type_ignores=[])), str(source), 'exec'), scope)
Reference = scope['Reference']


def run(name, shape):
    model = Reference()
    try:
        model.check(name, SimpleNamespace(shape=tuple(shape)))
        return None
    except Exception as exc:
        return ['error', str(exc)]


cases = []


def add(label, name, shape):
    cases.append({'label': label, 'name': name, 'shape': shape,
                  'expected': run(name, shape)})


add('scalar', 'model.layers.0.attn.input_scale', [])
add('one-vector', 'model.layers.0.attn.input_scale', [1])
add('one-matrix', 'model.layers.0.attn.input_scale', [1, 1])
add('singleton-rank-four', 'model.layers.0.attn.input_scale', [1, 1, 1, 1])
add('zero-length', 'model.layers.0.attn.input_scale', [0])
add('two-elements', 'model.layers.0.attn.input_scale', [2])
add('zero-axis-product', 'model.layers.0.attn.input_scale', [0, 9])
add('empty-axis-product', 'model.layers.0.attn.input_scale', [2, 0, 1])
add('batch-singleton-with-zero', 'layer/odd.input_scale', [1, 0])
add('quoted-name', "layer's.attn.input_scale", [2])

rng = random.Random(960118)
for index in range(512):
    rank = rng.randrange(0, 6)
    shape = [rng.randrange(0, 5) for _ in range(rank)]
    if rng.random() < 0.2:
        shape = [1] * rng.randrange(0, 6)
    name = f'model.layers.{rng.randrange(0, 96)}.{rng.choice(["attn", "mlp", "experts.2.up_proj"])}.input_scale'
    add(f'seed-{index}', name, shape)

Path(sys.argv[1]).write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} FP8 input-scale shape cases from b13726 source')
