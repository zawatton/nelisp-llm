#!/usr/bin/env python3
"""Execute b13726 JanusProVisionModel.__init__ hparam fallback cases.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/januspro.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
vision = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'JanusProVisionModel')
method = next(n for n in vision.body if isinstance(n, ast.FunctionDef) and n.name == '__init__')
method.decorator_list = []
for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    arg.annotation = None
method.returns = None
base_module = ast.parse('class StubMmprojModel:\n'
                        '    def __init__(self, *args, **kwargs):\n'
                        '        self.hparams_vision = kwargs.get("hparams_vision")\n')
child = ast.ClassDef(name='JanusProVisionModel',
                     bases=[ast.Name(id='StubMmprojModel', ctx=ast.Load())],
                     keywords=[], body=[method], decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[*base_module.body, child], type_ignores=[])),
             str(source), 'exec'), scope)

def execute(hparams):
    try:
        model = scope['JanusProVisionModel'](hparams_vision=hparams)
        return {'hparams': model.hparams_vision}
    except Exception as exc:
        return {'error': f'{type(exc).__name__}: {exc}'}

cases = []
def add(label, hparams):
    cases.append({'label': label, 'hparams': hparams, 'expected': execute(hparams)})

add('none-asserts', None)
add('empty-config', {})
add('existing-intermediate', {'intermediate_size': 123, 'hidden_size': 7, 'mlp_ratio': 2})
add('existing-null-preserved', {'intermediate_size': None, 'hidden_size': 7, 'mlp_ratio': 2})
add('missing-hidden', {'mlp_ratio': 2})
add('missing-ratio', {'hidden_size': 7})
add('null-hidden', {'hidden_size': None, 'mlp_ratio': 2})
add('null-ratio', {'hidden_size': 7, 'mlp_ratio': None})
add('ratio-half-even-down', {'hidden_size': 1, 'mlp_ratio': 2.5})
add('ratio-half-even-up', {'hidden_size': 1, 'mlp_ratio': 3.5})
add('negative-half-even', {'hidden_size': -1, 'mlp_ratio': 2.5})
add('ratio-rounded-up', {'hidden_size': 5, 'mlp_ratio': 2.9})
add('ratio-rounded-down', {'hidden_size': 5, 'mlp_ratio': 2.1})

for seed in range(32):
    rng = random.Random(0xB13726 + seed)
    for index in range(40):
        h = {}
        if rng.random() < 0.85: h['hidden_size'] = rng.choice([None, 0, 1, 3, 7, 32, 128, 1024])
        if rng.random() < 0.85: h['mlp_ratio'] = rng.choice([None, 0.0, 0.5, 1.5, 2.0, 2.5, 3.5, 4.25])
        if rng.random() < 0.3: h['intermediate_size'] = rng.choice([None, 0, 1, 16, 256])
        if rng.random() < 0.4: h['other'] = rng.choice([None, 'vision', 1])
        add(f'random-{seed}-{index}', h)

out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} Janus-Pro initialization cases from b13726 source')
