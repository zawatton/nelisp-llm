#!/usr/bin/env python3
"""Run b13726 _generate_nvfp4_tensors for isolated source-weight shapes."""
import ast
import json
import random
import re
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/base.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
klass = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ModelBase')
method = next(n for n in klass.body if isinstance(n, ast.FunctionDef) and n.name == '_generate_nvfp4_tensors')
method.returns = None
for arg in [*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs]:
    arg.annotation = None


class Torch:
    uint8 = 'uint8'
    float8_e4m3fn = 'float8_e4m3fn'
    float8_e5m2 = 'float8_e5m2'

    @staticmethod
    def tensor(value):
        return Tensor('float32', [], value)


class Tensor:
    def __init__(self, dtype, shape, value=1.0):
        self.dtype, self.shape, self.ndim, self.value = dtype, tuple(shape), len(shape), value

    def float(self):
        return self

    def sum(self):
        return self.value


class Lazy:
    @staticmethod
    def to_eager(tensor):
        return tensor


class Logger:
    def info(self, *args):
        pass


class Reference:
    def find_hparam(self, *args, **kwargs):
        return 0

    def _nvfp4_pack(self, weight, scale):
        self.events.append(['pack', list(weight.shape), list(scale.shape)])
        return bytearray(b'packed'), list(weight.shape)

    def _repack_nvfp4(self, name, weight, scale, scale2, input_scale):
        self.events.append(['dense', name])

    def _flush_nvfp4_experts(self, key, blocks, scales, inputs, shapes, names, bid, proj):
        self.events.append(['experts', bid, proj, len(blocks[key])])
        blocks.pop(key)
        scales.pop(key)
        inputs.pop(key)
        shapes.pop(key)
        names.pop(key)


scope = {'torch': Torch, 'LazyTorchTensor': Lazy, 'logger': Logger(), 're': re}
node = ast.ClassDef(name='Generated', bases=[], keywords=[], body=[method], decorator_list=[])
exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), str(source), 'exec'), scope)
GeneratedMethod = scope['Generated']._generate_nvfp4_tensors


def run(case):
    name = case['name']
    weight = Tensor(case['dtype'], case['weight_shape'])
    model = Reference()
    model.events = []
    model.model_tensors = {name: lambda: weight}
    if case['scale_shape'] is not None:
        scale = Tensor('float16', case['scale_shape'])
        model.model_tensors[name.replace('.weight', '.weight_scale')] = lambda: scale
    if case['scale2']:
        scale2 = Tensor('float32', [], case.get('scale2_value', 0.75))
        model.model_tensors[name.replace('.weight', '.weight_scale_2')] = lambda: scale2
    if case.get('input_scale'):
        input_scale = Tensor('float32', [], case.get('input_value', 1.0))
        model.model_tensors[name.replace('.weight', '.input_scale')] = lambda: input_scale
    model.model_tensors['leftover.k_scale'] = lambda: Tensor('float32', [], 2.0)
    try:
        GeneratedMethod(model)
        error = None
    except Exception as exc:
        error = str(exc)
    return {'events': model.events, 'error': error, 'remaining': sorted(model.model_tensors)}


cases = []


def add(label, name, dtype, weight_shape, scale_shape, scale2, input_scale=False):
    case = {'label': label, 'name': name, 'dtype': dtype,
            'weight_shape': weight_shape, 'scale_shape': scale_shape,
            'scale2': scale2, 'input_scale': input_scale}
    got = run(case)
    if got['error'] is not None:
        case['expected'] = ['error', got['error']]
    elif not got['events']:
        case['expected'] = 'skip'
    elif got['events'][-1][0] == 'dense':
        case['expected'] = ['repack', 'dense']
    else:
        case['expected'] = ['repack', 'expert']
    cases.append(case)


add('uint8-without-scale-errors', 'model.layers.0.mlp.gate_proj.weight', 'uint8', [2, 32], None, False)
add('float16-without-scale-skips', 'model.layers.0.mlp.gate_proj.weight', 'float16', [2, 32], None, False)
add('fp8-e4m3-skips', 'model.layers.1.mlp.gate_proj.weight', 'float8_e4m3fn', [2, 32], [2, 4], False)
add('fp8-e5m2-skips', 'model.layers.1.mlp.gate_proj.weight', 'float8_e5m2', [2, 32], [2, 4], True)
add('one-dimensional-scale-skips', 'model.layers.2.mlp.gate_proj.weight', 'uint8', [2, 32], [2], True)
add('weight-rank-error', 'model.layers.2.mlp.gate_proj.weight', 'uint8', [32], [2, 4], True)
add('rows-mismatch-error', 'model.layers.3.mlp.gate_proj.weight', 'uint8', [2, 32], [3, 4], True)
add('columns-mismatch-error', 'model.layers.3.mlp.gate_proj.weight', 'uint8', [2, 32], [2, 3], True)
add('missing-scale-two-errors', 'model.layers.4.mlp.gate_proj.weight', 'uint8', [2, 32], [2, 4], False)
add('dense-repack', 'model.layers.5.mlp.gate_proj.weight', 'uint8', [2, 32], [2, 4], True, True)
add('expert-repack-gate', 'model.layers.6.mlp.experts.2.gate_proj.weight', 'uint8', [2, 32], [2, 4], True)
add('expert-alias-w1', 'model.layers.6.mlp.experts.2.w1.weight', 'uint8', [2, 32], [2, 4], True)
add('expert-nonprojection-is-dense', 'model.layers.6.mlp.experts.2.other.weight', 'uint8', [2, 32], [2, 4], True)

rng = random.Random(415042)
for index in range(256):
    layer = rng.randrange(0, 64)
    dtype = rng.choice(['uint8', 'float16', 'bfloat16', 'float8_e4m3fn', 'float8_e5m2'])
    rows = rng.randrange(1, 5)
    blocks = rng.randrange(1, 7)
    mode = rng.randrange(7)
    if mode == 0:
        weight_shape = [rows * 8]
    elif mode == 1:
        weight_shape = [rows, blocks * 8 + 1]
    else:
        weight_shape = [rows, blocks * 8]
    scale_shape = None if mode == 2 else ([rows] if mode == 3 else [rows, blocks])
    if mode == 4:
        scale_shape = [rows + 1, blocks]
    if mode == 5:
        scale_shape = [rows, max(1, blocks - 1)]
    scale2 = rng.random() >= 0.25
    kind = rng.choice(['gate_proj', 'up_proj', 'down_proj', 'w1', 'w2', 'w3', 'other'])
    if rng.random() < 0.5:
        name = f'model.layers.{layer}.mlp.experts.{rng.randrange(0, 8)}.{kind}.weight'
    else:
        name = f'model.layers.{layer}.mlp.{kind}.weight'
    add(f'seed-{index}', name, dtype, weight_shape, scale_shape, scale2)

Path(sys.argv[1]).write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} NVFP4 source-weight action cases from b13726')
