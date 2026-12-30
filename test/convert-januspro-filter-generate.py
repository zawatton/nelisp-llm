#!/usr/bin/env python3
"""Execute b13726 JanusProModel.filter_tensors for parity cases.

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
janus = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'JanusProModel')
model_base = next(n for n in base_tree.body if isinstance(n, ast.ClassDef) and n.name == 'ModelBase')
methods = []
for owner in (model_base, janus):
    method = next(n for n in owner.body if isinstance(n, ast.FunctionDef)
                  and n.name == 'filter_tensors')
    method.decorator_list = [ast.Name(id='classmethod', ctx=ast.Load())]
    for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
        arg.annotation = None
    method.returns = None
    methods.append(method)
base_node = ast.ClassDef(name='StubModelBase', bases=[ast.Name(id='object', ctx=ast.Load())],
                         keywords=[], body=[methods[0]], decorator_list=[])
child_node = ast.ClassDef(name='JanusProModel', bases=[ast.Name(id='StubModelBase', ctx=ast.Load())],
                          keywords=[], body=[methods[1]], decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base_node, child_node], type_ignores=[])),
             str(source), 'exec'), scope)

sentinel = object()
def execute(name):
    result = scope['JanusProModel'].filter_tensors((name, sentinel))
    return None if result is None else [result[0], result[1] is sentinel]

cases = []
def add(label, name):
    cases.append({'label': label, 'name': name, 'expected': execute(name)})

prefixes = ('model.vision_model.', 'model.aligner.', 'model.vqmodel.',
            'model.generation_embeddings.', 'model.generation_aligner.',
            'model.generation_head.')
for prefix in prefixes:
    add(f'skip-{prefix}', prefix + 'layers.0.weight')
    add(f'near-{prefix}', prefix.removesuffix('.') + '.layers.0.weight')
add('rewrite-expert-bias', 'language_model.model.layers.2.e_score_correction_bias')
add('rewrite-language-model', 'language_model.model.layers.0.weight')
add('unchanged', 'model.layers.0.self_attn.q_proj.weight')

rng = random.Random(0xB13726)
for seed in range(32):
    rng.seed(0xB13726 + seed)
    for index in range(40):
        prefix = rng.choice((*prefixes, 'model.layers.', 'language_model.', 'vision_model.', ''))
        suffix = rng.choice(['weight', 'bias', 'e_score_correction_bias', 'embed_tokens.weight'])
        name = prefix + f'block_{rng.randrange(0, 64)}.' + suffix
        if rng.random() < 0.2 and prefix in prefixes:
            name = prefix[:-1] + name[len(prefix):]
        add(f'random-{seed}-{index}', name)

out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} Janus-Pro filter cases from b13726 source')
