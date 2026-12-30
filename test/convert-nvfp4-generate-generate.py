#!/usr/bin/env python3
"""Run b13726 NVFP4 generation orchestration on synthetic tensor records."""
import ast
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import gguf

source = Path('/tmp/llama-ref/src/conversion/base.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
base = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'ModelBase')


def get_method(name):
    method = next(node for node in base.body if isinstance(node, ast.FunctionDef) and node.name == name)
    method.returns = None
    for arg in [*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs]:
        arg.annotation = None
    return method


class Torch:
    uint8 = 'uint8'
    float8_e4m3fn = 'float8_e4m3fn'
    float8_e5m2 = 'float8_e5m2'

    @staticmethod
    def tensor(value):
        return Tensor('float32', value)


class Tensor:
    def __init__(self, dtype, data):
        self.dtype = dtype
        self.data = np.asarray(data)
        self.shape = self.data.shape
        self.ndim = self.data.ndim

    def float(self):
        return Tensor('float32', self.data.astype(np.float32))

    def sum(self):
        return np.float32(self.data.sum(dtype=np.float32))

    def numpy(self):
        return self.data

    def numel(self):
        return self.data.size


class Lazy:
    @staticmethod
    def to_eager(tensor):
        return tensor


class Writer:
    def __init__(self):
        self.events = []

    def add_tensor(self, name, data, raw_dtype=None):
        if raw_dtype is not None:
            payload = '__NVFP4_BYTES__'
            dtype = raw_dtype.name if hasattr(raw_dtype, 'name') else raw_dtype
        else:
            payload = np.asarray(data).tolist()
            dtype = None
        self.events.append(['add_tensor', name, payload, dtype])


class Logger:
    def info(self, *args):
        pass


methods = [get_method(name) for name in (
    '_generate_nvfp4_tensors', '_repack_nvfp4', '_flush_nvfp4_experts',
    '_write_scale_tensor', '_write_scales_tensor', '_scale_is_trivial')]
reference_node = ast.ClassDef(name='Reference', bases=[], keywords=[], body=methods, decorator_list=[])
scope = {'np': np, 'gguf': gguf, 'torch': Torch, 'LazyTorchTensor': Lazy,
         'logger': Logger(), 're': re}
exec(compile(ast.fix_missing_locations(ast.Module(body=[reference_node], type_ignores=[])),
             str(source), 'exec'), scope)
Reference = scope['Reference']


def map_name(self, name):
    return self.mapping.get(name, 'mapped.' + name)


def tag(self, hf_name, gguf_name):
    self.gguf_writer.events.append(['tag_prec_a4', hf_name, gguf_name])


def pack(self, weight, scale):
    rows = weight.shape[0]
    marker = int(weight.data.flat[0]) if weight.data.size else 0
    raw = np.full((rows, (scale.shape[1] // 4) * 36), marker, dtype=np.uint8)
    return raw, [rows, (scale.shape[1] // 4) * 64]


Reference.map_tensor_name = map_name
Reference._tag_prec_a4 = tag
Reference._nvfp4_pack = pack


def run(case):
    model = Reference()
    model.gguf_writer = Writer()
    model.model_tensors = {}
    model.mapping = case['mapping']
    model.expert_count = case['n_experts']
    model.find_hparam = lambda *args, **kwargs: model.expert_count
    for record in case['records']:
        name, dtype, data = record
        tensor = Tensor(dtype, data)
        model.model_tensors[name] = (lambda value=tensor: value)
    error = None
    try:
        model._generate_nvfp4_tensors()
    except Exception as exc:
        error = str(exc)
    return {'events': model.gguf_writer.events, 'remaining': list(model.model_tensors),
            'error': error}


cases = []


def add(label, records, n_experts):
    mapping = {}
    for name, dtype, data in records:
        if name.endswith('.weight'):
            mapping[name] = 'gguf.' + name
            expert = __import__('re').search(r'\.experts\.[0-9]+\.(gate_proj|up_proj|down_proj|w1|w2|w3)\.weight$', name)
            if expert:
                layer = __import__('re').search(r'\.layers\.([0-9]+)\.', name)
                projection = {'w1': 'gate_proj', 'w2': 'down_proj', 'w3': 'up_proj'}.get(expert.group(1), expert.group(1))
                bid = int(layer.group(1)) if layer else 0
                merged = f'model.layers.{bid}.mlp.experts.{projection}.weight'
                mapping.setdefault(merged, 'gguf.merged.' + merged)
    case = {'label': label, 'records': records, 'mapping': mapping, 'n_experts': n_experts}
    result = run(case)
    case['expected'] = result
    cases.append(case)


def weight_records(name, seed, rows=1, blocks=4, scale2=0.75, input_scale=None, dtype='uint8'):
    rng = random.Random(seed)
    weight = [[rng.randrange(256) for _ in range(blocks * 8)] for _ in range(rows)]
    scale = [[rng.randrange(128, 256) for _ in range(blocks)] for _ in range(rows)]
    return [(name, dtype, weight),
            (name.replace('.weight', '.weight_scale'), 'uint8', scale),
            (name.replace('.weight', '.weight_scale_2'), 'float32', [scale2])] + (
                [(name.replace('.weight', '.input_scale'), 'float32', [input_scale])]
                if input_scale is not None else [])


add('single-dense', weight_records('model.layers.0.mlp.gate_proj.weight', 1, input_scale=1.0), 0)
add('dense-nontrivial-input', weight_records('model.layers.1.mlp.up_proj.weight', 2, rows=2, scale2=0.5, input_scale=0.75), 0)
records = []
records += weight_records('model.layers.2.mlp.experts.2.gate_proj.weight', 3, scale2=0.5, input_scale=0.75)
records += weight_records('model.layers.2.mlp.experts.0.gate_proj.weight', 4, scale2=0.25, input_scale=1.0)
records += weight_records('model.layers.2.mlp.experts.1.gate_proj.weight', 5, scale2=2.0, input_scale=0.5)
add('expert-threshold-and-sort', records, 3)
records = weight_records('model.mlp.experts.5.w1.weight', 6, scale2=0.25, input_scale=0.25)
add('alias-projection-and-fallback-layer', records, 0)
add('skipped-fp8-and-aux-cleanup', [
    ('model.layers.0.mlp.q_proj.weight', 'float8_e4m3fn', [[1] * 32]),
    ('model.layers.0.mlp.q_proj.weight_scale', 'uint8', [[128] * 4]),
    ('leftover.k_scale', 'float32', [1.0]),
    ('leftover.v_scale', 'float32', [1.0]),
    ('untouched.bias', 'float32', [1.0])], 0)
add('missing-uint8-scale', [('model.layers.3.mlp.down_proj.weight', 'uint8', [[1] * 32])], 0)
add('missing-second-scale', [
    ('model.layers.4.mlp.down_proj.weight', 'uint8', [[1] * 32]),
    ('model.layers.4.mlp.down_proj.weight_scale', 'uint8', [[128] * 4])], 0)

for master_seed in [773502, 110038, 202612]:
    rng = random.Random(master_seed)
    for index in range(128):
        layer = rng.randrange(0, 48)
        rows = rng.randrange(1, 4)
        records = []
        kind = rng.choice(['dense', 'experts', 'mixed', 'skip'])
        if kind in ('dense', 'mixed'):
            name = f'model.layers.{layer}.mlp.{rng.choice(["gate_proj", "up_proj", "down_proj"])}.weight'
            records += weight_records(name, master_seed + index + 40, rows,
                                      scale2=rng.choice([0.125, 0.5, 1.5]),
                                      input_scale=rng.choice([0.25, 0.75, 1.0, 1.0000005]))
        if kind in ('experts', 'mixed'):
            proj = rng.choice(['gate_proj', 'up_proj', 'down_proj', 'w1', 'w2', 'w3'])
            count = rng.randrange(1, 5)
            ids = list(range(count)); rng.shuffle(ids)
            for expert in ids:
                name = f'model.layers.{layer}.mlp.experts.{expert}.{proj}.weight'
                records += weight_records(name, master_seed + index * 10 + expert, rows,
                                          scale2=rng.choice([0.25, 0.5, 2.0]),
                                          input_scale=rng.choice([0.25, 1.0, 1.0000005]))
        if kind == 'skip':
            name = f'model.layers.{layer}.mlp.proj.weight'
            records.append((name, rng.choice(['float16', 'bfloat16']), [[1] * 32]))
        records += [(f'model.layers.{layer}.mlp.experts.{index}.gate_proj.bias', 'float32', [1.0]),
                    (f'aux.{index}.k_scale', 'float32', [1.0])]
        add(f'seed-{master_seed}-{index}', records, rng.choice([0, 1, 2, 3, 5]))

Path(sys.argv[1]).write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} NVFP4 generation cases through b13726 source')
