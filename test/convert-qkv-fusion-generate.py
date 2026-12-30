#!/usr/bin/env python3
"""Execute b13726 ModelBase.prepare_qkv_fusion on synthetic maps.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.
"""
import ast
import json
import random
import sys
import types
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/base.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
base = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ModelBase')
method = next(n for n in base.body if isinstance(n, ast.FunctionDef)
              and n.name == 'prepare_qkv_fusion')
method.decorator_list = []
for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    arg.annotation = None
method.returns = None

class TensorTypes:
    ATTN_Q = 'ATTN_Q'
    ATTN_K = 'ATTN_K'
    ATTN_V = 'ATTN_V'
    ATTN_QKV = 'ATTN_QKV'

class FakeMap:
    def __init__(self, mapping): self.mapping = mapping
    def get_type_and_name(self, name, try_suffixes):
        if name in self.mapping: return tuple(self.mapping[name])
        for suffix in try_suffixes:
            if name.endswith(suffix) and name[:-len(suffix)] in self.mapping:
                tensor_type, target = self.mapping[name[:-len(suffix)]]
                return tensor_type, target + suffix
        return None

class FakeTensor:
    def __init__(self, dtype): self.dtype = dtype

class ModelBase:
    pass

class Logger:
    def __init__(self): self.messages = []
    def warning(self, message): self.messages.append(message)

logger = Logger()
gguf = types.SimpleNamespace(MODEL_TENSOR=TensorTypes,
                              MODEL_TENSORS={'test': {TensorTypes.ATTN_QKV}})
torch = types.SimpleNamespace(float8_e4m3fn='float8_e4m3fn')
scope = {'ModelBase': ModelBase, 'gguf': gguf, 'logger': logger, 'torch': torch}
exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
              str(source), 'exec'), scope)
reference = scope['prepare_qkv_fusion']

def execute(case):
    gguf.MODEL_TENSORS['test'] = ({TensorTypes.ATTN_QKV} if case.get('supports_qkv', True) else set())
    model = ModelBase()
    model._fusable_qkv_weight_layers = set()
    model._fusable_qkv_bias_layers = set()
    model.fuse_qkv = case['fuse_qkv']
    model.model_arch = 'test'
    model._fp8_as_q8 = case['fp8_as_q8']
    model.tensor_map = FakeMap({row['source']: (row['type'], row['target'])
                                for row in case['mapping']})
    model.model_tensors = {
        item['name']: (lambda dtype=item['dtype']: FakeTensor(dtype))
        for item in case['tensors']}
    logger.messages = []
    reference(model)
    return {'weights': sorted(model._fusable_qkv_weight_layers),
            'biases': sorted(model._fusable_qkv_bias_layers),
            'warnings': list(logger.messages)}

cases = []
def add(name, fuse, fp8_as_q8, mapping, tensors, supports_qkv=True):
    case = {'name': name, 'fuse_qkv': fuse, 'fp8_as_q8': fp8_as_q8,
            'supports_qkv': supports_qkv,
            'mapping': mapping, 'tensors': tensors}
    case['expected'] = execute(case)
    cases.append(case)

def triple(bid, present=('ATTN_Q', 'ATTN_K', 'ATTN_V'), suffixes=('.weight',)):
    mapping, tensors = [], []
    for index, tensor_type in enumerate(present):
        for suffix in suffixes:
            source_base = f'source.{bid}.{tensor_type.lower()}'
            target_base = f'model.layers.{bid}.{tensor_type.lower()}'
            mapping.append({'source': source_base, 'type': tensor_type, 'target': target_base})
            tensors.append({'name': source_base + suffix, 'dtype': 'float32'})
    return mapping, tensors

mapping, tensors = triple(0)
add('complete-weights-no-bias', True, False, mapping, tensors)
mapping, tensors = triple(1, suffixes=('.weight', '.bias'))
add('complete-weights-and-biases', True, False, mapping, tensors)
mapping, tensors = triple(2, present=('ATTN_Q', 'ATTN_V'))
add('missing-key-projection', True, False, mapping, tensors)
mapping, tensors = triple(3)
for item in tensors:
    if item['name'].endswith('attn_v.weight'): item['dtype'] = 'float8_e4m3fn'
add('preserved-fp8-skips-layer', True, False, mapping, tensors)
add('fp8-as-q8-allows-layer', True, True, mapping, tensors)
mapping, tensors = triple(4)
add('fusion-disabled', False, False, mapping, tensors)
add('architecture-has-no-fused-qkv', True, False, mapping, tensors, supports_qkv=False)

for seed in (551031, 218117, 700183, 359921, 836629, 119401, 407339, 973241,
             642019, 102877, 483917, 226333, 914131, 308657, 761923, 677119):
    rng = random.Random(seed)
    for case_id in range(96):
        mapping, tensors = [], []
        for bid in range(rng.randrange(0, 6)):
            for tensor_type in ('ATTN_Q', 'ATTN_K', 'ATTN_V'):
                if rng.random() < 0.25: continue
                for suffix in rng.sample(['.weight', '.bias'], k=rng.randrange(1, 3)):
                    source_base = f'source.{bid}.{tensor_type.lower()}'
                    target_base = f'model.layers.{bid}.{tensor_type.lower()}'
                    direct = rng.choice([True, False])
                    mapping.append({'source': source_base + suffix if direct else source_base,
                                    'type': tensor_type,
                                    'target': target_base + suffix if direct else target_base})
                    tensors.append({'name': source_base + suffix,
                                    'dtype': rng.choice(['float32', 'float16', 'float8_e4m3fn'])})
        # Add unrelated and unmapped entries to exercise the method's filtering.
        if rng.random() < .5:
            tensors.append({'name': f'unmapped.{case_id}.weight', 'dtype': 'float8_e4m3fn'})
            mapping.append({'source': f'unrelated.{case_id}.weight', 'type': 'FFN_UP',
                            'target': f'model.layers.{case_id}.ffn_up.weight'})
        add(f'seed-{seed}-{case_id}', rng.choice([True, False]),
            rng.choice([True, False]), mapping, tensors,
            supports_qkv=rng.choice([True, False]))

Path(sys.argv[1]).write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} QKV fusion cases from b13726 source')
