#!/usr/bin/env python3
"""Execute b13726 Gemma3NModel.set_gguf_parameters on generated configs.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import math
import random
import struct
import sys
from pathlib import Path
from statistics import NormalDist

import gguf

conversion = Path('/tmp/llama-ref/src/conversion')
base_tree = ast.parse((conversion / 'base.py').read_text(encoding='utf-8'))
gemma_tree = ast.parse((conversion / 'gemma.py').read_text(encoding='utf-8'))
base = next(n for n in base_tree.body if isinstance(n, ast.ClassDef) and n.name == 'ModelBase')
text = next(n for n in base_tree.body if isinstance(n, ast.ClassDef) and n.name == 'TextModel')
gemma = next(n for n in gemma_tree.body if isinstance(n, ast.ClassDef) and n.name == 'Gemma3Model')
gemma3n = next(n for n in gemma_tree.body if isinstance(n, ast.ClassDef) and n.name == 'Gemma3NModel')
find_hparam = next(n for n in base.body if isinstance(n, ast.FunctionDef) and n.name == 'find_hparam')
methods = [next(n for n in cls.body if isinstance(n, ast.FunctionDef)
                and n.name == 'set_gguf_parameters') for cls in (text, gemma, gemma3n)]
for fn in [find_hparam, *methods]:
    fn.decorator_list = []
    for arg in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs):
        arg.annotation = None
    fn.returns = None

stubs = ast.parse('''
class ModelBase:
    pass
class TextModel(ModelBase):
    pass
class Gemma3Model(TextModel):
    pass
class Gemma3NModel(Gemma3Model):
    pass
''')
stubs.body[0].body = [find_hparam]
for cls, fn in zip(stubs.body[1:], methods):
    cls.body = [fn]
scope = {'gguf': gguf, 'logger': type('Logger', (), {'info': staticmethod(lambda *_: None)})}
exec(compile(ast.fix_missing_locations(stubs), str(conversion / 'gemma.py'), 'exec'), scope)

class Writer:
    def __init__(self): self.calls = []
    def __getattr__(self, name):
        def add(*args): self.calls.append([name, *args])
        return add

class Tensor:
    def __init__(self, value): self.value = struct.unpack('f', struct.pack('f', float(value)))[0]
    def item(self): return self.value

class Normal:
    def icdf(self, tensor): return Tensor(NormalDist().inv_cdf(tensor.value))

class Torch:
    distributions = type('Distributions', (), {'normal': type('NormalMod', (), {'Normal': lambda *_: Normal()})})
    @staticmethod
    def tensor(value, dtype=None): return Tensor(value)
    float32 = object()
scope['torch'] = Torch

def execute(case):
    model = scope['Gemma3NModel']()
    model.hparams = case['hparams']
    model.rope_parameters = case['rope_parameters']
    model.block_count = case['block_count']
    model.ftype = gguf.LlamaFileType(case['file_type'])
    model.gguf_writer = Writer()
    try:
        model.set_gguf_parameters()
    except Exception as error:
        return {'error': f'{type(error).__name__}: {error}'}
    return {'calls': model.gguf_writer.calls}

def make_case(label, rng):
    sparsity = [rng.choice([0.001, 0.01, 0.025, 0.1, 0.2, 0.5, 0.8, 0.9, 0.975, 0.99, 0.999])
                for _ in range(rng.randrange(1, 9))]
    layers = [rng.choice(['sliding_attention', 'full_attention', 'other'])
              for _ in range(rng.randrange(1, 17))]
    return {'label': label,
            'hparams': {'max_position_embeddings': rng.choice([128, 512, 2048, 131072]),
                        'hidden_size': rng.choice([128, 256, 512, 2048]),
                        'intermediate_size': rng.choice([256, 512, 1024, 8192]),
                        'num_attention_heads': rng.choice([2, 4, 8, 16]),
                        'num_hidden_layers': len(layers), 'head_dim': rng.choice([32, 64, 128, 256]),
                        'rms_norm_eps': rng.choice([1e-6, 1e-5, 1e-4]),
                        'sliding_window_pattern': 1,
                        'altup_active_idx': rng.randrange(0, 4),
                        'altup_num_inputs': 4,
                        'hidden_size_per_layer_input': rng.choice([64, 128, 256, 512]),
                        'num_kv_shared_layers': rng.randrange(0, len(layers) + 1),
                        'activation_sparsity_pattern': sparsity,
                        'layer_types': layers},
            'rope_parameters': {}, 'block_count': len(layers),
            'file_type': int(gguf.LlamaFileType.MOSTLY_F16)}

cases = []
for seed in range(80):
    rng = random.Random(0xB13726 + seed)
    for index in range(16):
        case = make_case(f'random-{seed}-{index}', rng)
        case['expected'] = execute(case)
        cases.append(case)
Path(sys.argv[1]).write_text(json.dumps(cases, allow_nan=True), encoding='utf-8')
print(f'generated {len(cases)} Gemma3n parameter cases from b13726 source')
