#!/usr/bin/env python3
"""Execute b13726 JambaModel.prepare_tensors for parity cases.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/jamba.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
jamba = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'JambaModel')
method = next(n for n in jamba.body if isinstance(n, ast.FunctionDef)
              and n.name == 'prepare_tensors')
method.decorator_list = []
for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    arg.annotation = None
method.returns = None
base = ast.parse('class StubTextModel:\n'
                 '    def prepare_tensors(self):\n'
                 '        return None\n')
child = ast.ClassDef(name='JambaModel', bases=[ast.Name(id='StubTextModel', ctx=ast.Load())],
                     keywords=[], body=[method], decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[*base.body, child], type_ignores=[])),
             str(source), 'exec'), scope)

def execute(buckets):
    model = scope['JambaModel']()
    model._experts = None if buckets is None else [dict.fromkeys(names, True) for names in buckets]
    try:
        model.prepare_tensors()
    except Exception as exc:
        return {'error': f'{type(exc).__name__}: {exc}'}
    return {'ok': True}

cases = []
def add(label, buckets):
    cases.append({'label': label, 'buckets': buckets, 'expected': execute(buckets)})

add('none', None)
add('empty-list', [])
add('zero-layers', [[] for _ in range(0)])
add('one-empty-layer', [[]])
add('empty-multi-layer', [[], [], []])
add('one-pending', [['model.layers.0.feed_forward.experts.0.down_proj.weight']])
add('ordered-three', [['model.layers.2.feed_forward.experts.0.down_proj.weight',
                       'model.layers.2.feed_forward.experts.1.down_proj.weight',
                       'model.layers.2.feed_forward.experts.0.up_proj.weight']])
add('two-layers', [['layer0.a', 'layer0.b'], ['layer1.c']])
add('null-buckets', None)

rng = random.Random(0xB13726)
for seed in range(32):
    rng.seed(0xB13726 + seed)
    for index in range(40):
        bucket_count = rng.randrange(0, 9)
        buckets = []
        for layer in range(bucket_count):
            count = rng.randrange(0, 8)
            buckets.append([f'model.layers.{layer}.feed_forward.experts.{expert}.'
                            f'{rng.choice(["down_proj", "gate_proj", "up_proj"])}.weight'
                            for expert in rng.sample(range(0, 16), count)])
        add(f'random-{seed}-{index}', buckets)

out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} Jamba prepare cases from b13726 source')
