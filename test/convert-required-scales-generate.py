#!/usr/bin/env python3
"""Execute the b13726 final required-scale validation block."""
import ast
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import gguf

source = Path('/tmp/llama-ref/src/conversion/base.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
base = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'ModelBase')
prepare = next(node for node in base.body if isinstance(node, ast.FunctionDef) and node.name == 'prepare_tensors')
start = next(index for index, node in enumerate(prepare.body)
             if isinstance(node, ast.Assign) and any(
                 isinstance(target, ast.Name) and target.id == 'tensor_names'
                 for target in node.targets))
statements = prepare.body[start:start + 2]
include = next(node for node in base.body
               if isinstance(node, ast.FunctionDef) and node.name == '_include_ple_tensor')
include.returns = None
for arg in [*include.args.posonlyargs, *include.args.args, *include.args.kwonlyargs]:
    arg.annotation = None
function = ast.FunctionDef(name='validate', args=ast.arguments(posonlyargs=[], args=[ast.arg(arg='self')],
                               kwonlyargs=[], kw_defaults=[], defaults=[]),
                           body=statements + [ast.Return(value=ast.Constant(value=None))],
                           decorator_list=[], returns=None)
scope = {'gguf': gguf}
klass = ast.ClassDef(name='Reference', bases=[], keywords=[], body=[include, function], decorator_list=[])
exec(compile(ast.fix_missing_locations(ast.Module(body=[klass], type_ignores=[])), str(source), 'exec'), scope)
Reference = scope['Reference']


def run(case):
    model = Reference()
    model.ple_only = case['ple_only']
    model._has_ple = False
    model.gguf_writer = SimpleNamespace(tensors=[
        {name: SimpleNamespace(dtype=getattr(gguf.GGMLQuantizationType, dtype))
         for name, dtype in shard}
        for shard in case['shards']])
    try:
        model.validate()
        return None
    except Exception as exc:
        return ['error', str(exc)]


cases = []
ple_name = gguf.TENSOR_NAMES[gguf.MODEL_TENSOR.PER_LAYER_TOKEN_EMBD] + '.weight'


def add(label, records, ple_only=False, seed=0):
    rng = random.Random(seed)
    shards = [[] for _ in range(rng.randrange(1, 4))]
    for record in records:
        shards[rng.randrange(len(shards))].append(record)
    case = {'label': label, 'ple_only': ple_only, 'shards': shards}
    case['expected'] = run(case)
    cases.append(case)


add('empty-shards', [], seed=1)
add('nvfp4-scale-present', [('layers.0.ffn.weight', 'NVFP4'), ('layers.0.ffn.scale', 'F32')], seed=2)
add('nvfp4-scale-missing', [('layers.1.ffn.weight', 'NVFP4')], seed=3)
add('fp8-scale-missing', [('layers.2.attn_q.weight', 'F8_E4M3')], seed=4)
add('other-dtype-needs-no-scale', [('layers.3.attn_q.weight', 'F16')], seed=5)
add('ple-only-skips-ple-scale', [(ple_name, 'NVFP4')], ple_only=True, seed=6)
add('ple-only-still-requires-regular-scale', [(ple_name, 'NVFP4'), ('layers.0.x.weight', 'NVFP4')], ple_only=True, seed=7)

rng = random.Random(870512)
for index in range(512):
    records = []
    for item in range(rng.randrange(0, 10)):
        layer = rng.randrange(0, 96)
        name = f'layers.{layer}.{rng.choice(["attn_q", "ffn", "output", "norm"])}.weight'
        dtype = rng.choice(['NVFP4', 'F8_E4M3', 'F16', 'F32', 'Q8_0'])
        records.append((name, dtype))
        if rng.random() < 0.58:
            records.append((name.removesuffix('.weight') + '.scale', 'F32'))
    if rng.random() < 0.4:
        records.append((ple_name, rng.choice(['NVFP4', 'F8_E4M3'])))
        if rng.random() < 0.5:
            records.append((ple_name.removesuffix('.weight') + '.scale', 'F32'))
    add(f'seed-{index}', records, rng.random() < 0.35, seed=index + 500)

Path(sys.argv[1]).write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} final scale-validation cases from b13726 source')
