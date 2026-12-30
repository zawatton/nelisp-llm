#!/usr/bin/env python3
"""Execute b13726 Gemma4Model.set_gguf_parameters on random configs.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

import gguf

conversion = Path('/tmp/llama-ref/src/conversion')
base_tree = ast.parse((conversion / 'base.py').read_text(encoding='utf-8'))
gemma_tree = ast.parse((conversion / 'gemma.py').read_text(encoding='utf-8'))
def cls(tree, name): return next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
def method(class_node, name):
    fn = next(n for n in class_node.body if isinstance(n, ast.FunctionDef) and n.name == name)
    fn.decorator_list = []
    for arg in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs): arg.annotation = None
    fn.returns = None
    return fn
find_hparam = method(cls(base_tree, 'ModelBase'), 'find_hparam')
text_params = method(cls(base_tree, 'TextModel'), 'set_gguf_parameters')
gemma3_params = method(cls(gemma_tree, 'Gemma3Model'), 'set_gguf_parameters')
gemma4_params = method(cls(gemma_tree, 'Gemma4Model'), 'set_gguf_parameters')
stubs = ast.parse('''
class ModelBase:
    pass
class TextModel(ModelBase):
    pass
class Gemma3Model(TextModel):
    pass
class Gemma4Model(Gemma3Model):
    pass
''')
stubs.body[0].body = [find_hparam]
for node, fn in zip(stubs.body[1:], [text_params, gemma3_params, gemma4_params]):
    node.body = [fn]
scope = {'gguf': gguf,
         'logger': type('Logger', (), {'info': staticmethod(lambda *_: None)})}
exec(compile(ast.fix_missing_locations(stubs), str(conversion / 'gemma.py'), 'exec'), scope)

class Writer:
    def __init__(self): self.calls = []
    def __getattr__(self, name):
        def add(*args): self.calls.append([name, *args])
        return add

def execute(case):
    model = scope['Gemma4Model']()
    model.hparams = case['hparams']
    model.rope_parameters = case['rope_parameters']
    model.block_count = case['block_count']
    model.ftype = gguf.LlamaFileType(case['file_type'])
    model.gguf_writer = Writer()
    try: model.set_gguf_parameters()
    except Exception as error: return {'error': f'{type(error).__name__}: {error}'}
    return {'calls': model.gguf_writer.calls}

def make_case(label, rng, full_dim=None, per_layer=None, **overrides):
    n_layers = rng.randrange(1, 13)
    layers = [rng.choice(['full_attention', 'sliding_attention']) for _ in range(n_layers)]
    hp = {'max_position_embeddings': rng.choice([128, 512, 2048, 131072]),
          'hidden_size': rng.choice([128, 256, 512]),
          'intermediate_size': rng.choice([256, 512, 1024]),
          'num_attention_heads': rng.choice([2, 4, 8]),
          'num_hidden_layers': n_layers, 'head_dim': rng.choice([32, 64, 128]),
          'rms_norm_eps': rng.choice([1e-6, 1e-5]), 'sliding_window_pattern': 1,
          'num_kv_shared_layers': rng.randrange(n_layers + 1),
          'layer_types': layers, 'num_key_value_heads': rng.choice([2, 4, 8]),
          'num_global_key_value_heads': rng.choice([None, 1, 2, 4]),
          'partial_rotary_factor': 1.0}
    if full_dim is not None: hp['global_head_dim'] = full_dim
    if per_layer is not None: hp['per_layer_config'] = per_layer
    hp.update(overrides)
    return {'label': label, 'hparams': hp, 'rope_parameters': {},
            'block_count': n_layers, 'file_type': int(gguf.LlamaFileType.MOSTLY_F16)}

cases = []
rng = random.Random(0xB13726)
cases.append(make_case('explicit-global-dim', rng, 128))
cases.append(make_case('per-layer-global-dim', rng, None,
                       {'0': {'head_dim': 128, 'num_key_value_heads': 2}}))
cases.append(make_case('no-global-dim', rng))
cases.append(make_case('double-wide-mlp', rng, 128, use_double_wide_mlp=True))
cases.append(make_case('expert-size-alias', rng, 128, None, moe_intermediate_size=777))
for seed in range(64):
    rng = random.Random(0xB13726 + seed)
    for index in range(16):
        layers = [rng.choice(['full_attention', 'sliding_attention'])
                  for _ in range(rng.randrange(1, 13))]
        per_layer = None
        if rng.random() < .65:
            per_layer = {str(i): {'head_dim': rng.choice([32, 64, 128]),
                                  'num_key_value_heads': rng.choice([1, 2, 4])}
                         for i in range(rng.randrange(0, len(layers) + 1))}
        hp_over = {'layer_types': layers}
        if rng.random() < .5: hp_over['use_double_wide_mlp'] = rng.choice([True, False])
        if rng.random() < .5: hp_over['expert_intermediate_size'] = rng.choice([0, 64, 128, 256])
        case = make_case(f'random-{seed}-{index}', rng,
                         rng.choice([None, 64, 128, 256]), per_layer, **hp_over)
        case['hparams']['layer_types'] = layers
        if rng.random() < .45: case['hparams']['num_global_key_value_heads'] = None
        cases.append(case)
for case in cases: case['expected'] = execute(case)
Path(sys.argv[1]).write_text(json.dumps(cases), encoding='utf-8')
print(f'generated {len(cases)} Gemma4 parameter cases from b13726 source')
