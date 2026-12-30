#!/usr/bin/env python3
"""Execute b13726 NanbeigeModel.set_gguf_parameters on generated hparams.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/nanbeige.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
model_class = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                   and n.name == 'NanbeigeModel')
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
class Logger:
    def info(self, *_): pass
reference_class = ast.ClassDef(name='Reference', bases=[ast.Name(id='Parent', ctx=ast.Load())],
                               keywords=[], body=[method], decorator_list=[])
scope = {'Parent': Parent, 'logger': Logger()}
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
def add(label, hparams, parent_operations=None):
    if parent_operations is None:
        parent_operations = [['add_context_length', 4096], ['add_block_count', 36]]
    case = {'label': label, 'hparams': hparams,
            'parent_operations': parent_operations}
    case['expected'] = execute(case)
    cases.append(case)

add('defaults', {})
add('zero-count-floors-to-one', {'num_loops': 0})
add('negative-count-floors-to-one', {'num_loops': -7})
add('positive-count', {'num_loops': 5})
add('decimal-string', {'num_loops': '12'})
add('float-truncates', {'num_loops': 3.75})
add('false-flags', {'num_loops': False, 'skip_loop_final_norm': False})
add('truthy-list', {'num_loops': [2], 'skip_loop_final_norm': [0]})
add('empty-parent', {'num_loops': 1, 'skip_loop_final_norm': True}, [])
add('missing-loop-but-skip', {'skip_loop_final_norm': 'yes'})
for value in ('bad', '1.2', '--1', '12x', {}, [3]):
    add(f'invalid-{type(value).__name__}-{str(value)[:12]}', {'num_loops': value})

rng = random.Random(0xB13726)
loop_values = [None, False, True, 0, 1, 2, -1, -100, 1.9, 4.7,
               '', '0', '1', '+2', '-4', ' 7 ', '1_0', '١٢', 'bad',
               '2.5', [], [3], {}, {'n': 3}]
skip_values = [None, False, True, 0, 1, '', 'false', '0', [], [0], {}, {'x': 1}]
for seed in range(24):
    rng.seed(0xB13726 + seed)
    for index in range(40):
        hparams = {}
        if rng.randrange(5): hparams['num_loops'] = rng.choice(loop_values)
        if rng.randrange(5): hparams['skip_loop_final_norm'] = rng.choice(skip_values)
        parent = []
        for _ in range(rng.randrange(0, 4)):
            parent.append([rng.choice(['add_context_length', 'add_block_count', 'add_head_count']),
                           rng.choice([0, 1, 16, 4096])])
        add(f'random-{seed}-{index}', hparams, parent)

out = Path(sys.argv[1])
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} Nanbeige override cases from b13726 source')
