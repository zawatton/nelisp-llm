#!/usr/bin/env python3
"""Execute b13726 JaisModel.prepare_tensors for source parity cases.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/jais.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
jais = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'JaisModel')
method = next(n for n in jais.body if isinstance(n, ast.FunctionDef)
              and n.name == 'prepare_tensors')
method.decorator_list = []
for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    arg.annotation = None
method.returns = None
parent = ast.ClassDef(name='TextModel', bases=[], keywords=[],
                      body=[ast.parse('def prepare_tensors(self): pass').body[0]],
                      decorator_list=[])
child = ast.ClassDef(name='JaisModel', bases=[ast.Name(id='TextModel', ctx=ast.Load())],
                     keywords=[], body=[method], decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[parent, child], type_ignores=[])),
             str(source), 'exec'), scope)

class Writer:
    def __init__(self): self.calls = []
    def add_max_alibi_bias(self, value): self.calls.append(['add_max_alibi_bias', value])

def execute(value):
    model = object.__new__(scope['JaisModel'])
    model.max_alibi_bias = value
    model.gguf_writer = Writer()
    model.prepare_tensors()
    return {'operations': model.gguf_writer.calls}

cases = []
def add(label, value):
    cases.append({'label': label, 'max_alibi_bias': value, 'expected': execute(value)})

for label, value in [('default', 8.0), ('zero', 0), ('negative', -3),
                     ('fraction', 2.5), ('large', 1024)]:
    add(label, value)
rng = random.Random(0xB13726)
for seed in range(32):
    rng.seed(0xB13726 + seed)
    for index in range(40):
        add(f'random-{seed}-{index}', rng.choice([-16, -1, 0, 1, 2.5, 8, 64, 1024]))

out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} Jais prepare cases from b13726 source')
