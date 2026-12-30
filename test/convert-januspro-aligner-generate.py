#!/usr/bin/env python3
"""Execute b13726 Janus-Pro aligner tensor mapping for parity cases.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

source = Path('/tmp/llama-ref/src/conversion/januspro.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
vision = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'JanusProVisionModel')
method = next(n for n in vision.body if isinstance(n, ast.FunctionDef)
              and n.name == '_map_aligner_tensor')
method.decorator_list = []
for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    arg.annotation = None
method.returns = None
base = ast.parse('class StubMmprojModel:\n'
                 '    def format_tensor_name(self, tensor_type, bid=None, suffix=".weight"):\n'
                 '        return f"mm.{bid}" + suffix\n')
child = ast.ClassDef(name='JanusProVisionModel',
                     bases=[ast.Name(id='StubMmprojModel', ctx=ast.Load())],
                     keywords=[], body=[method], decorator_list=[])
scope = {'gguf': SimpleNamespace(MODEL_TENSOR=SimpleNamespace(V_MMPROJ='V_MMPROJ'))}
exec(compile(ast.fix_missing_locations(ast.Module(body=[*base.body, child], type_ignores=[])),
             str(source), 'exec'), scope)

sentinel = object()
def execute(name):
    model = scope['JanusProVisionModel']()
    try:
        result = model._map_aligner_tensor(sentinel, name)
    except Exception as exc:
        return {'error': f'{type(exc).__name__}: {exc}'}
    return {'mapped': [[tensor_name, data is sentinel] for tensor_name, data in result]}

cases = []
def add(label, name):
    cases.append({'label': label, 'name': name, 'expected': execute(name)})

for prefix in ('model.aligner.', 'aligner.'):
    add(f'{prefix}fc1-weight', prefix + 'fc1.weight')
    add(f'{prefix}fc1-bias', prefix + 'fc1.bias')
    add(f'{prefix}hidden-zero', prefix + 'hidden_layers.0.weight')
    add(f'{prefix}hidden-two-bias', prefix + 'hidden_layers.2.bias')
    add(f'{prefix}hidden-leading-zero', prefix + 'hidden_layers.007.weight')
    add(f'{prefix}hidden-plus-index', prefix + 'hidden_layers.+3.weight')
    add(f'{prefix}hidden-missing-parts', prefix + 'hidden_layers.3')
    add(f'{prefix}hidden-empty-index', prefix + 'hidden_layers..weight')
    add(f'{prefix}hidden-invalid-index', prefix + 'hidden_layers.xyz.weight')
    add(f'{prefix}other-layer', prefix + 'layers.0.weight')
add('unsupported-prefix', 'vision.aligner.fc1.weight')
add('bare-aligner', 'aligner.')

rng = random.Random(0xB13726)
for seed in range(32):
    rng.seed(0xB13726 + seed)
    for index in range(40):
        prefix = rng.choice(['model.aligner.', 'aligner.', 'bad.aligner.', 'model.alignerX.'])
        kind = rng.choice(['fc1.weight', 'fc1.bias', 'hidden_layers.0.weight',
                           'hidden_layers.12.bias', 'hidden_layers.x.weight',
                           'hidden_layers.', 'other.weight', 'other.bias'])
        add(f'random-{seed}-{index}', prefix + kind)

out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} Janus-Pro aligner cases from b13726 source')
