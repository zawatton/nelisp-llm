#!/usr/bin/env python3
"""Execute b13726 JanusProVisionModel.filter_tensors for parity cases.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/januspro.py')
base_source = Path('/tmp/llama-ref/src/conversion/base.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
base_tree = ast.parse(base_source.read_text(encoding='utf-8'), filename=str(base_source))
janus = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'JanusProVisionModel')
mmproj = next(n for n in base_tree.body if isinstance(n, ast.ClassDef) and n.name == 'MmprojModel')
model_base = next(n for n in base_tree.body if isinstance(n, ast.ClassDef) and n.name == 'ModelBase')
methods = []
for owner in (model_base, mmproj, janus):
    method = next(n for n in owner.body if isinstance(n, ast.FunctionDef)
                  and n.name == 'filter_tensors')
    method.decorator_list = [ast.Name(id='classmethod', ctx=ast.Load())]
    for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
        arg.annotation = None
    method.returns = None
    methods.append(method)
base_node = ast.ClassDef(name='StubModelBase', bases=[ast.Name(id='object', ctx=ast.Load())],
                         keywords=[], body=[methods[0]], decorator_list=[])
mmproj_node = ast.ClassDef(name='StubMmprojModel', bases=[ast.Name(id='StubModelBase', ctx=ast.Load())],
                           keywords=[], body=[methods[1]], decorator_list=[])
child_node = ast.ClassDef(name='JanusProVisionModel', bases=[ast.Name(id='StubMmprojModel', ctx=ast.Load())],
                          keywords=[], body=[methods[2]], decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base_node, mmproj_node, child_node], type_ignores=[])),
             str(source), 'exec'), scope)

sentinel = object()
def execute(name):
    result = scope['JanusProVisionModel'].filter_tensors((name, sentinel))
    return None if result is None else [result[0], result[1] is sentinel]

cases = []
def add(label, name):
    cases.append({'label': label, 'name': name, 'expected': execute(name)})

prefixes = ('model.vqmodel.', 'vqmodel.', 'model.generation_embeddings.',
            'generation_embeddings.', 'model.generation_aligner.',
            'generation_aligner.', 'model.generation_head.', 'generation_head.')
for prefix in prefixes:
    add(f'skip-{prefix}', prefix + 'layers.0.weight')
    add(f'near-{prefix}', prefix[:-1] + 'layers.0.weight')
add('language-model-skipped', 'prefix.language_model.model.layers.1.weight')
add('rewrite-expert-bias', 'model.layers.2.e_score_correction_bias')
add('ordinary-name-retained', 'model.vision_model.encoder.layers.0.weight')

rng = random.Random(0xB13726)
for seed in range(32):
    rng.seed(0xB13726 + seed)
    for index in range(40):
        prefix = rng.choice((*prefixes, 'language_model.', 'model.layers.', 'vision_model.', ''))
        suffix = rng.choice(['weight', 'bias', 'e_score_correction_bias', 'embed_tokens.weight'])
        add(f'random-{seed}-{index}', prefix + f'layer_{rng.randrange(0, 64)}.' + suffix)

out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} Janus-Pro vision filter cases from b13726 source')
