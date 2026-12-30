#!/usr/bin/env python3
"""Execute b13726's FP8 expert input-scale scalar extraction."""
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
expression = next(n for n in ast.walk(prepare) if isinstance(n, ast.Call)
                  and isinstance(n.func, ast.Name) and n.func.id == 'float'
                  and len(n.args) == 1 and isinstance(n.args[0], ast.Subscript)
                  and ast.unparse(n.args[0]) == 'input_scale[0]')
assignment = ast.Assign(targets=[ast.Name('input_scale', ast.Store())],
                        value=ast.Call(ast.Attribute(ast.Name('np', ast.Load()), 'asarray', ast.Load()),
                                       [ast.Name('values', ast.Load())],
                                       [ast.keyword(arg='dtype', value=ast.Attribute(ast.Name('np', ast.Load()),
                                                                                     'float32', ast.Load()))]))
method = ast.FunctionDef(name='run', args=ast.arguments(posonlyargs=[], args=[ast.arg(arg='values')],
    kwonlyargs=[], kw_defaults=[], defaults=[]), body=[assignment, ast.Return(expression)],
    decorator_list=[])
scope = {'np': np}
exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
              str(source), 'exec'), scope)

cases = []
def f32(value):
    return struct.unpack('<f', struct.pack('<f', value))[0]

def add(label, value):
    value = f32(value)
    cases.append({'name': label, 'values': [value], 'expected': scope['run']([value])})

for label, value in (
    ('unit', 1.0), ('zero', 0.0), ('negative-zero', -0.0), ('small', 0.25),
    ('negative', -3.5), ('large', 65504.0), ('rounding', 1.00000006),
    ('subnormal', 1.401298464324817e-45), ('normal-min', 1.1754943508222875e-38),
):
    add(label, value)

for seed in (716503, 920429, 114349):
    rng = random.Random(seed)
    for index in range(128):
        value = rng.choice([-3.4e38, -65504.0, -1.0, -0.0, 0.0, 1e-45,
                            0.1, 0.5, 1.0, 2.0, 65504.0, 3.4e38,
                            rng.uniform(-1e6, 1e6)])
        add(f'seed-{seed}-{index}', value)

Path(sys.argv[1]).write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} FP8 expert input-scale value cases from b13726')
