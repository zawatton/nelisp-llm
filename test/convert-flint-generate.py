#!/usr/bin/env python3
"""Execute b13726 FlintModel.set_gguf_parameters on generated hparams.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/flint.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
model_class = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                   and n.name == 'FlintModel')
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
    model.block_count = case['block_count']
    model.parent_operations = case.get('parent_operations', [])
    model.gguf_writer = Writer()
    try:
        model.set_gguf_parameters()
    except Exception as exc:
        return {'error': f'{type(exc).__name__}: {exc}'}
    return {'operations': model.gguf_writer.calls}

cases = []
def add(label, hparams, block_count=4, parent_operations=None):
    if parent_operations is None: parent_operations = [['add_context_length', 4096]]
    case = {'label': label, 'hparams': hparams, 'block_count': block_count,
            'parent_operations': parent_operations}
    case['expected'] = execute(case)
    cases.append(case)

base = {'mlp_only_layers': [0, 1], 'shared_expert_intermediate_size': 256,
        'moe_intermediate_size': 128, 'norm_topk_prob': True,
        'sliding_window': 512, 'layer_types': ['full_attention', 'sliding_attention',
                                               'full_attention', 'sliding_attention'],
        'no_rope_layer_indices': [1, 3]}
add('dense-prefix', base)
add('no-dense-layers', {**base, 'mlp_only_layers': []}, 0)
add('all-dense-layers', {**base, 'mlp_only_layers': [0, 1, 2, 3]})
add('non-prefix-dense-layers', {**base, 'mlp_only_layers': [0, 2]},
    parent_operations=[])
add('reordered-dense-layers', {**base, 'mlp_only_layers': [1, 0]},
    parent_operations=[])
add('empty-layer-patterns', {**base, 'mlp_only_layers': [], 'layer_types': [],
                            'no_rope_layer_indices': []}, 0)
add('negative-shared-ratio', {**base, 'shared_expert_intermediate_size': -9,
                              'moe_intermediate_size': 4})
add('zero-moe-width', {**base, 'moe_intermediate_size': 0}, parent_operations=[])
for key in ('mlp_only_layers', 'shared_expert_intermediate_size',
            'moe_intermediate_size', 'norm_topk_prob', 'sliding_window',
            'layer_types', 'no_rope_layer_indices'):
    missing_hparam = dict(base)
    del missing_hparam[key]
    add(f'missing-{key}', missing_hparam, parent_operations=[])

rng = random.Random(0xB13726)
for seed in range(32):
    rng.seed(0xB13726 + seed)
    for index in range(40):
        blocks = rng.randrange(0, 13)
        dense_count = rng.randrange(0, blocks + 1)
        hparams = {
            'mlp_only_layers': list(range(dense_count)),
            'shared_expert_intermediate_size': rng.randrange(0, 20001),
            'moe_intermediate_size': rng.randrange(1, 8193),
            'norm_topk_prob': rng.choice([True, False, 0, 0.5, 1]),
            'sliding_window': rng.choice([0, 1, 128, 512, 2048]),
            'layer_types': [rng.choice(['full_attention', 'sliding_attention', 'unknown'])
                            for _ in range(rng.randrange(0, 14))],
            'no_rope_layer_indices': [rng.randrange(-2, 15)
                                      for _ in range(rng.randrange(0, 8))],
        }
        parent = [['add_context_length', rng.choice([0, 4096])]]
        add(f'random-{seed}-{index}', hparams, blocks, parent)

out = Path(sys.argv[1])
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} Flint parameter cases from b13726 source')
