#!/usr/bin/env python3
"""Execute b13726 ModelBase.hadamard_folded_names on synthetic manifests.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.
"""
import ast
import io
import json
import random
import sys
import types
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/base.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
base = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ModelBase')
method = next(n for n in base.body if isinstance(n, ast.FunctionDef)
              and n.name == 'hadamard_folded_names')
method.decorator_list = []
for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    arg.annotation = None
method.returns = None

class FakePath:
    def __init__(self, manifest): self.manifest = manifest
    def __truediv__(self, other): return self
    def is_file(self): return self.manifest is not None
    def open(self, *args, **kwargs): return io.StringIO(json.dumps(self.manifest))

class ModelBase:
    pass

scope = {'ModelBase': ModelBase, 'json': json}
exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
              str(source), 'exec'), scope)
reference = scope['hadamard_folded_names']

def execute(case):
    model = ModelBase()
    model.dir_model = FakePath(case['manifest'])
    if case['has_cache']:
        model._hadamard_folded_names = set(case['cached'])
    return sorted(reference(model))

cases = []
def add(name, manifest, cached=None, has_cache=False):
    case = {'name': name, 'manifest': manifest, 'cached': cached or [],
            'has_cache': has_cache}
    case['expected'] = execute(case)
    cases.append(case)

add('absent-manifest', None)
add('empty-tensor-list', {'tensors': []})
add('filters-invalid-records', {'tensors': [None, [], {'name': 7}, {'other': 'x'},
                                           {'name': 'blk.0.attn_q.weight'}]})
add('unique-valid-name-set', {'tensors': [
    {'name': 'token_embd.weight'}, {'name': 'token_embd.weight'},
    {'name': 'blk.2.ffn_up.weight'}, {'name': ''}]})
add('cached-empty-result-wins', {'tensors': [{'name': 'ignored.weight'}]}, [], True)
add('cached-populated-result-wins', None, ['cached.b.weight', 'cached.a.weight'], True)

for seed in (147431, 804673, 530719, 218347, 679109, 356131, 931273, 765607,
             294071, 842063, 501337, 624119, 390661, 973873, 108407, 456829,
             721163, 539911, 267251, 887123, 698603, 141097, 960917, 418231):
    rng = random.Random(seed)
    for case_id in range(48):
        manifest = None
        if rng.random() < 0.8:
            records = []
            for index in range(rng.randrange(0, 14)):
                record_kind = rng.randrange(4)
                if record_kind == 0:
                    records.append({'name': f'blk.{rng.randrange(0, 80)}.ffn_{rng.choice(["up", "down", "gate"])}.weight'})
                elif record_kind == 1:
                    records.append({'name': rng.choice(['', 'token_embd.weight', 'output.weight'])})
                elif record_kind == 2:
                    records.append({'name': rng.choice([None, 7, ['bad']])})
                else:
                    records.append(rng.choice([None, [], 'bad-record', {'other': case_id}]))
            manifest = {'tensors': records}
        has_cache = rng.random() < 0.25
        cached = rng.sample([f'cached.{i}.weight' for i in range(12)],
                            k=rng.randrange(0, 6)) if has_cache else []
        add(f'seed-{seed}-{case_id}', manifest, cached, has_cache)

Path(sys.argv[1]).write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} Hadamard folded-name cases from b13726 source')
