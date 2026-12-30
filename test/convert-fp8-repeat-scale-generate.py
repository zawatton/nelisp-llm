#!/usr/bin/env python3
"""Execute b13726's `np.repeat' FP8 output-scale expression."""
import ast
import json
import random
import struct
import sys
from pathlib import Path

import numpy as np

source = Path('/tmp/llama-ref/src/conversion/base.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
klass = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ModelBase')
prepare = next(n for n in klass.body if isinstance(n, ast.FunctionDef)
               and n.name == '_prepare_fp8_e4m3_tensors')
repeat = next(n for n in ast.walk(prepare) if isinstance(n, ast.Call)
              and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name)
              and n.func.value.id == 'np' and n.func.attr == 'repeat'
              and len(n.args) == 2 and isinstance(n.args[1], ast.Name)
              and n.args[1].id == 'n_scales')

class Rewrite(ast.NodeTransformer):
    def visit_Call(self, node):
        if (isinstance(node.func, ast.Attribute) and node.func.attr == 'numpy'
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in ('target_scale', 'input_scale')):
            return ast.copy_location(ast.Name('values', ast.Load()), node)
        return self.generic_visit(node)

expression = Rewrite().visit(repeat)
method = ast.FunctionDef(name='run', args=ast.arguments(posonlyargs=[], args=[
    ast.arg(arg='values'), ast.arg(arg='n_scales')], kwonlyargs=[], kw_defaults=[], defaults=[]),
    body=[ast.Return(expression)], decorator_list=[])
scope = {'np': np}
exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
              str(source), 'exec'), scope)

cases = []
def f32(value):
    return struct.unpack('<f', struct.pack('<f', value))[0]

def add(label, values, repeats):
    values = [f32(value) for value in values]
    expected = scope['run'](np.asarray(values, dtype=np.float32), repeats).tolist()
    cases.append({'name': label, 'values': values, 'repeats': repeats,
                  'expected': [f32(value) for value in expected]})

add('one-scale-once', [0.5], 1)
add('one-scale-per-seven-experts', [0.5], 7)
add('channel-scales-per-expert', [0.5, 0.25, 0.125], 3)
add('empty-scale-vector', [], 7)
add('zero-experts', [1.0, 2.0], 0)
add('large-positive-and-negative', [65504.0, -65504.0], 2)

for seed in (716431, 920351, 114271):
    rng = random.Random(seed)
    for index in range(128):
        values = [rng.choice([-65504.0, -2.0, -0.0, 0.0, 0.5, 1.0, 2.0,
                              65504.0, rng.uniform(-100.0, 100.0)])
                  for _ in range(rng.randrange(0, 18))]
        add(f'seed-{seed}-{index}', values, rng.randrange(0, 9))

Path(sys.argv[1]).write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} FP8 scale-repeat cases from b13726 source')
