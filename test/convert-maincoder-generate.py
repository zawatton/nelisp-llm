#!/usr/bin/env python3
"""Execute b13726 MaincoderModel.set_gguf_parameters on generated hparams.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/maincoder.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
model_class = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                   and n.name == 'MaincoderModel')
method = next(n for n in model_class.body if isinstance(n, ast.FunctionDef)
              and n.name == 'set_gguf_parameters')
method.decorator_list = []
for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    arg.annotation = None
method.returns = None

class Writer:
    def __init__(self): self.calls = []
    def __getattr__(self, name):
        def add(*args): self.calls.append([name, *args])
        return add
class Parent:
    def set_gguf_parameters(self):
        for name, *args in self.parent_operations:
            getattr(self.gguf_writer, name)(*args)
reference_class = ast.ClassDef(name='Reference', bases=[ast.Name(id='Parent', ctx=ast.Load())],
                               keywords=[], body=[method], decorator_list=[])
scope = {'Parent': Parent}
exec(compile(ast.fix_missing_locations(ast.Module(body=[reference_class], type_ignores=[])),
             str(source), 'exec'), scope)
Reference = scope['Reference']

def execute(case):
    model = Reference()
    model.hparams = case['hparams']
    model.parent_operations = case['parent_operations']
    model.gguf_writer = Writer()
    try:
        model.set_gguf_parameters()
    except Exception as exc:
        return {'error': f'{type(exc).__name__}: {exc}'}
    return {'operations': model.gguf_writer.calls}

cases = []
def add(label, head_dim, present=True, parent_operations=None):
    hparams = {'sentinel': 'kept'}
    if present: hparams['head_dim'] = head_dim
    if parent_operations is None:
        parent_operations = [['add_context_length', 2048], ['add_block_count', 24]]
    case = {'label': label, 'hparams': hparams,
            'parent_operations': parent_operations}
    case['expected'] = execute(case)
    cases.append(case)

add('missing', None, present=False)
add('json-null', None)
add('zero', 0)
add('false-is-present', False)
add('true-is-present', True)
add('integer-head-dim', 128)
add('float-head-dim', 96.0)
add('string-head-dim', 'opaque')
add('list-head-dim', [32, 64])
add('empty-parent-operations', 64, parent_operations=[])
add('no-head-with-empty-parent', None, parent_operations=[])

rng = random.Random(0xB13726)
head_values = [None, False, True, 0, 1, 16, 32, 64, 80, 96, 128, 256,
               32.0, 1.5, '', 'head', [], [16], [32, 64], {'dim': 64}]
for seed in range(24):
    rng.seed(0xB13726 + seed)
    for index in range(40):
        present = bool(rng.randrange(4))
        value = rng.choice(head_values)
        parent = []
        for _ in range(rng.randrange(0, 4)):
            parent.append([rng.choice(['add_context_length', 'add_block_count', 'add_head_count']),
                           rng.choice([0, 1, 32, 2048, 'opaque'])])
        add(f'random-{seed}-{index}', value, present, parent)

out = Path(sys.argv[1])
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} Maincoder override cases from b13726 source')
