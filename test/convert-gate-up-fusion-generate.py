#!/usr/bin/env python3
"""Execute b13726 ModelBase.prepare_gate_up_fusion on synthetic maps.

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
              and n.name == 'prepare_gate_up_fusion')
method.decorator_list = []
for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    arg.annotation = None
method.returns = None

class TensorTypes:
    FFN_GATE_EXP = 'FFN_GATE_EXP'
    FFN_UP_EXP = 'FFN_UP_EXP'
    FFN_GATE_UP_EXP = 'FFN_GATE_UP_EXP'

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
torch = types.SimpleNamespace(float8_e4m3fn='float8_e4m3fn')
scope = {'ModelBase': ModelBase, 'gguf': types.SimpleNamespace(MODEL_TENSOR=TensorTypes),
         'logger': logger, 're': __import__('re'), 'torch': torch}
exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
              str(source), 'exec'), scope)
reference = scope['prepare_gate_up_fusion']

def execute(case):
    model = ModelBase()
    model._unfusable_gate_up_layers = set()
    model.fuse_gate_up_exps = case['fuse_gate_up']
    model._fp8_as_q8 = case['fp8_as_q8']
    model.tensor_map = FakeMap({row['source']: (row['type'], row['target'])
                                for row in case['mapping']})
    model.model_tensors = {
        item['name']: (lambda dtype=item['dtype']: FakeTensor(dtype))
        for item in case['tensors']}
    logger.messages = []
    try:
        reference(model)
    except StopIteration:
        return {"error": "StopIteration"}
    return {'layers': sorted(model._unfusable_gate_up_layers),
            'warnings': list(logger.messages)}

cases = []
def add(name, fuse, fp8_as_q8, mapping, tensors):
    case = {'name': name, 'fuse_gate_up': fuse, 'fp8_as_q8': fp8_as_q8,
            'mapping': mapping, 'tensors': tensors}
    case['expected'] = execute(case)
    cases.append(case)

add('empty-stream', True, False, [], [])
add('fp8-guard-fuse-disabled', False, False,
    [{'source': 'model.experts.gate.weight', 'type': 'FFN_GATE_EXP',
      'target': 'model.layers.4.ffn_gate_exps.weight'}],
    [{'name': 'model.experts.2.gate.weight', 'dtype': 'float8_e4m3fn'}])
add('fp8-as-q8-allows-fusion', True, True,
    [{'source': 'model.experts.gate.weight', 'type': 'FFN_GATE_EXP',
      'target': 'model.layers.4.ffn_gate_exps.weight'}],
    [{'name': 'model.experts.2.gate.weight', 'dtype': 'float8_e4m3fn'}])
add('preserved-fp8-blocks-layer', True, False,
    [{'source': 'model.experts.gate.weight', 'type': 'FFN_GATE_EXP',
      'target': 'model.layers.4.ffn_gate_exps.weight'}],
    [{'name': 'model.experts.2.gate.weight', 'dtype': 'float8_e4m3fn'}])
add('non-fp8-does-not-block-layer', True, False,
    [{'source': 'model.experts.up.weight', 'type': 'FFN_UP_EXP',
      'target': 'model.layers.7.ffn_up_exps.weight'}],
    [{'name': 'model.experts.1.up.weight', 'dtype': 'float16'}])
add('expert-map-without-layer-id-raises', True, False,
    [{'source': 'model.experts.gate.weight', 'type': 'FFN_GATE_EXP',
      'target': 'ffn_gate_exps.weight'}],
    [{'name': 'model.experts.3.gate.weight', 'dtype': 'float8_e4m3fn'}])

for seed in (270031, 810997, 347821, 590033, 136711, 927991, 400813, 638173,
             754111, 218579, 936341, 331337, 581471, 472979, 619027, 108821):
    rng = random.Random(seed)
    for case_id in range(96):
        mapping, tensors = [], []
        for bid in range(rng.randrange(0, 7)):
            for expert in range(rng.randrange(1, 5)):
                tensor_type = rng.choice(['FFN_GATE_EXP', 'FFN_UP_EXP',
                                          'FFN_GATE_UP_EXP', 'ATTN_Q', 'OTHER'])
                projection = {'FFN_GATE_EXP': 'gate', 'FFN_UP_EXP': 'up',
                              'FFN_GATE_UP_EXP': 'gate_up', 'ATTN_Q': 'q',
                              'OTHER': 'other'}[tensor_type]
                suffix = rng.choice(['.weight', '.bias', '.scale'])
                source_base = f'model.layers.{bid}.mlp.experts.{expert}.{projection}'
                merged_base = f'model.layers.{bid}.mlp.experts.{projection}'
                target_base = f'model.layers.{bid}.ffn_{projection}_exps'
                direct = rng.choice([True, False])
                mapping.append({'source': merged_base + suffix if direct else merged_base,
                                'type': tensor_type,
                                'target': target_base + suffix if direct else target_base})
                tensors.append({'name': source_base + suffix,
                                'dtype': rng.choice(['float32', 'float16', 'float8_e4m3fn'])})
        add(f'seed-{seed}-{case_id}', rng.choice([True, False]),
            rng.choice([True, False]), mapping, tensors)

Path(sys.argv[1]).write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} gate-up fusion cases from b13726 source')
