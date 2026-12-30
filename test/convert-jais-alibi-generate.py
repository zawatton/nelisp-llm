#!/usr/bin/env python3
"""Execute b13726's Jais ALiBi tensor branch for reference cases.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import math
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/jais.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
jais = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'JaisModel')
method = next(n for n in jais.body if isinstance(n, ast.FunctionDef)
              and n.name == 'modify_tensors')
method.decorator_list = []
for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    arg.annotation = None
method.returns = None
parent = ast.ClassDef(name='TextModel', bases=[], keywords=[], body=[ast.Pass()],
                      decorator_list=[])
child = ast.ClassDef(name='JaisModel', bases=[ast.Name(id='TextModel', ctx=ast.Load())],
                     keywords=[], body=[method], decorator_list=[])
scope = {'math': math}
exec(compile(ast.fix_missing_locations(ast.Module(body=[parent, child], type_ignores=[])),
             str(source), 'exec'), scope)

class Scalar:
    def __init__(self, value): self.value = value
    def item(self): return self.value

def execute(head_count, values):
    model = object.__new__(scope['JaisModel'])
    model.hparams = {'n_head': head_count}
    model.max_alibi_bias = 8.0
    try:
        outputs = list(model.modify_tensors([Scalar(v) for v in values],
                                            'relative_pe.slopes', None))
    except Exception as exc:
        return {'error': f'{type(exc).__name__}: {exc}'}
    return {'max_alibi_bias': model.max_alibi_bias, 'outputs': outputs}

cases = []
def add(label, head_count, values):
    cases.append({'label': label, 'head_count': head_count, 'values': values,
                  'expected': execute(head_count, values)})

for head in (1, 2, 3, 4, 8, 16, 24, 64):
    add(f'power-slope-head-{head}', head, [0.5])
add('ties-even-zero', 1, [math.sqrt(2.0)])
add('ties-even-two', 1, [2.0 ** 2.5])
add('non-power-of-two-head', 6, [0.25])
add('small-slope', 32, [2.0 ** -0.125])
add('empty-slopes', 8, [])
add('zero-heads', 0, [0.5])
add('zero-slope', 8, [0.0])
add('negative-slope', 8, [-0.5])

rng = random.Random(0xB13726)
for seed in range(32):
    rng.seed(0xB13726 + seed)
    for index in range(40):
        head = rng.randrange(1, 513)
        power = 2 ** math.floor(math.log2(head))
        slope = rng.choice([2.0 ** rng.randrange(-12, 9),
                            2.0 ** (0.5 / power),
                            2.0 ** (-0.5 / power),
                            2.0 ** (rng.randrange(-12, 9) / power)])
        add(f'random-{seed}-{index}', head, [slope])

out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} Jais ALiBi cases from b13726 source')
