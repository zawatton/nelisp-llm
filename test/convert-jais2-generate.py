#!/usr/bin/env python3
"""Execute b13726 JaisModel and Jais2Model parameter setters.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/jais.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
base_path = Path('/tmp/llama-ref/src/conversion/base.py')
base_tree = ast.parse(base_path.read_text(encoding='utf-8'), filename=str(base_path))
model_base = next(n for n in base_tree.body if isinstance(n, ast.ClassDef)
                  and n.name == 'ModelBase')
text_model = next(n for n in base_tree.body if isinstance(n, ast.ClassDef)
                  and n.name == 'TextModel')
find_hparam = next(n for n in model_base.body if isinstance(n, ast.FunctionDef)
                   and n.name == 'find_hparam')
parent_set = next(n for n in text_model.body if isinstance(n, ast.FunctionDef)
                  and n.name == 'set_gguf_parameters')
jais2_set = next(n for n in classes['Jais2Model'].body
                 if isinstance(n, ast.FunctionDef) and n.name == 'set_gguf_parameters')
for method in (find_hparam, parent_set, jais2_set):
    method.decorator_list = []
    for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
        arg.annotation = None
    method.returns = None
base_node = ast.ClassDef(name='ModelBase', bases=[ast.Name(id='object', ctx=ast.Load())],
                         keywords=[], body=[find_hparam], decorator_list=[])
parent_node = ast.ClassDef(name='TextModel', bases=[ast.Name(id='ModelBase', ctx=ast.Load())],
                           keywords=[], body=[parent_set], decorator_list=[])
child_node = ast.ClassDef(name='Jais2Model', bases=[ast.Name(id='TextModel', ctx=ast.Load())],
                          keywords=[], body=[jais2_set], decorator_list=[])
scope = {'logger': type('Logger', (), {'info': staticmethod(lambda *_: None)})}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base_node, parent_node, child_node], type_ignores=[])),
             str(source), 'exec'), scope)

class Writer:
    def __init__(self): self.calls = []
    def __getattr__(self, name):
        def add(*args): self.calls.append([name, *args])
        return add

def execute(case):
    model = scope['Jais2Model']()
    model.hparams = case['hparams']
    model.block_count = case['block_count']
    model.ftype = case['file_type']
    model.rope_parameters = {}
    model.gguf_writer = Writer()
    try: model.set_gguf_parameters()
    except Exception as exc: return {'error': f'{type(exc).__name__}: {exc}'}
    return {'operations': model.gguf_writer.calls}

cases = []
base = {'n_positions': 2048, 'n_embd': 768, 'n_inner': 3072, 'n_head': 12,
        'layer_norm_epsilon': 1e-5, 'hidden_size': 768,
        'num_attention_heads': 12}
def add(label, hparams, block_count, file_type):
    case = {'label': label, 'hparams': hparams, 'block_count': block_count,
            'file_type': file_type}
    case['expected'] = execute(case)
    cases.append(case)

add('fallback-head-dim', dict(base), 12, 'MOSTLY_F16')
add('explicit-head-dim', {**base, 'head_dim': 64}, 24, 'MOSTLY_BF16')
add('explicit-head-dim-still-needs-hidden',
    {k:v for k,v in base.items() if k != 'hidden_size'} | {'head_dim': 32},
    1, 'ALL_F32')
add('explicit-head-dim-still-needs-attention',
    {k:v for k,v in base.items() if k != 'num_attention_heads'} | {'head_dim': 32},
    1, 'ALL_F32')
add('zero-head-default', {**base, 'num_attention_heads': 0}, 0, 'MOSTLY_F16')
for key in ('n_positions', 'n_embd', 'n_inner', 'n_head', 'layer_norm_epsilon'):
    h = dict(base); del h[key]
    add(f'missing-parent-{key}', h, 2, 'MOSTLY_F16')

rng = random.Random(0xB13726)
for seed in range(32):
    rng.seed(0xB13726 + seed)
    for index in range(40):
        h = {'n_positions': rng.choice([0, 64, 512, 2048, 8192]),
             'n_embd': rng.choice([16, 32, 64, 128, 256, 512, 768, 1024]),
             'n_inner': rng.choice([0, 128, 512, 1024, 2048, 3072, 4096]),
             'n_head': rng.choice([1, 2, 4, 8, 12, 16, 32]),
             'layer_norm_epsilon': rng.choice([0.0, 1e-3, 1e-5, 1e-6]),
             'hidden_size': rng.choice([16, 32, 64, 128, 256, 512, 768]),
             'num_attention_heads': rng.choice([0, 1, 2, 4, 8, 12, 16]),
             'head_dim': rng.choice([None, 0, 16, 32, 64, 128])}
        if rng.random() < 0.2: h.pop('hidden_size')
        if rng.random() < 0.2: h.pop('num_attention_heads')
        if rng.random() < 0.3: h.pop('head_dim')
        add(f'random-{seed}-{index}', h, rng.randrange(0, 64),
            rng.choice(['ALL_F32', 'MOSTLY_F16', 'MOSTLY_BF16']))

out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} Jais2 parameter cases from b13726 source')
