#!/usr/bin/env python3
"""Execute b13726's final FP8 expert-scale merge branch."""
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
scale_loop = next(n for n in ast.walk(prepare) if isinstance(n, ast.For)
                  and isinstance(n.iter, ast.Call)
                  and isinstance(n.iter.func, ast.Name) and n.iter.func.id == 'chain'
                  and 'scale_tensors.items()' in ast.unparse(n.iter))
branch = next(n for n in ast.walk(scale_loop) if isinstance(n, ast.If)
              and isinstance(n.test, ast.Call) and isinstance(n.test.func, ast.Name)
              and n.test.func.id == 'isinstance' and ast.unparse(n.test.args[0]) == 'values')
method = ast.FunctionDef(name='run', args=ast.arguments(posonlyargs=[], args=[ast.arg(arg='values')],
    kwonlyargs=[], kw_defaults=[], defaults=[]), body=[branch, ast.Return(ast.Name('scale', ast.Load()))],
    decorator_list=[])
scope = {'np': np}
exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
              str(source), 'exec'), scope)

cases = []
def f32(value):
    return struct.unpack('<f', struct.pack('<f', value))[0]

def add(label, entries):
    entries = [[expert, [f32(value) for value in values]] for expert, values in entries]
    values = [(expert, np.asarray(data, dtype=np.float32)) for expert, data in entries]
    try:
        output = scope['run'](values)
        expected = output.tolist()
    except ValueError as error:
        expected = {'error': f'ValueError: {error}'}
    cases.append({'name': label, 'entries': entries, 'expected': expected})

add('scalar-experts-sort-ascending', [(9, [0.9]), (1, [0.1]), (4, [0.4])])
add('channel-experts-stack', [(2, [2.0, 2.25, 2.5]), (0, [0.0, 0.25, 0.5])])
add('one-scalar-expert', [(3, [0.75])])
add('one-channel-expert', [(3, [0.75, 0.5])])
add('empty-expert-list', [])
add('empty-channel-versus-empty-channel', [(1, []), (0, [])])
add('mismatched-channel-counts-error', [(0, [0.25, 0.5]), (1, [0.75])])
add('duplicate-expert-ids-keep-stable-order', [(2, [0.2]), (2, [0.3]), (1, [0.1])])

for seed in (716443, 920369, 114293):
    rng = random.Random(seed)
    for index in range(128):
        count = rng.randrange(0, 9)
        width = rng.randrange(0, 10)
        entries = [(rng.randrange(0, 16),
                    [rng.choice([-32.0, -1.0, -0.0, 0.0, 0.25, 1.0, 16.0,
                                 rng.uniform(-8.0, 8.0)]) for _ in range(width)])
                   for _ in range(count)]
        if entries and seed % 4 == 0 and index % 3 == 0:
            entries[-1][1].append(0.5)
        add(f'seed-{seed}-{index}', entries)

Path(sys.argv[1]).write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} FP8 expert-scale merge cases from b13726 source')
