#!/usr/bin/env python3
"""Source-execute b13726 Jamba tensor rewrites and write parity cases.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import math
import random
import sys
from pathlib import Path

import gguf

source = Path('/tmp/llama-ref/src/conversion/jamba.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
jamba = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'JambaModel')
method = next(n for n in jamba.body if isinstance(n, ast.FunctionDef)
              and n.name == 'modify_tensors')
method.decorator_list = []
for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    arg.annotation = None
method.returns = None

class Tensor:
    def __init__(self, data): self.data = data
    def squeeze(self): return Tensor(squeeze_data(self.data))
    def __neg__(self): return Tensor(map_number(self.data, lambda x: -x))

def map_number(data, fn):
    return [map_number(x, fn) for x in data] if isinstance(data, list) else fn(data)

def squeeze_data(data):
    if isinstance(data, list):
        if len(data) == 1: return squeeze_data(data[0])
        return [squeeze_data(x) for x in data]
    return data

class Torch:
    @staticmethod
    def exp(data): return Tensor(map_number(data.data, math.exp))
    @staticmethod
    def stack(data, dim=0): return Tensor([x.data for x in data])

class Logger:
    @staticmethod
    def debug(_message): pass

class Stub:
    def __init__(self, hparams, blocks):
        self.hparams, self.block_count = hparams, blocks
        self._experts = None
        self.tensor_map = gguf.get_tensor_name_map(gguf.MODEL_ARCH.JAMBA, blocks)
    def find_hparam(self, keys):
        for key in keys:
            if key in self.hparams: return self.hparams[key]
        raise KeyError(keys[0])
    def map_tensor_name(self, name):
        result = self.tensor_map.get_name(name, try_suffixes=('.weight', '.bias'))
        if result is None: raise ValueError(f'Can not map tensor {name!r}')
        return result
    def match_model_tensor_name(self, name, key, bid):
        names = gguf.TENSOR_NAMES
        if key not in gguf.MODEL_TENSORS[gguf.MODEL_ARCH.JAMBA]: return False
        target = names[key]
        if '{bid}' in target:
            if bid is None: return False
            target = target.format(bid=bid)
        elif bid is not None: return False
        return name == target + '.weight'

scope = {'torch': Torch, 'logger': Logger, 'gguf': gguf, 'Stub': Stub}
stub = ast.ClassDef(name='JambaModel', bases=[ast.Name(id='Stub', ctx=ast.Load())],
                    keywords=[], body=[method], decorator_list=[])
module = ast.Module(body=[stub], type_ignores=[])
exec(compile(ast.fix_missing_locations(module), str(source), 'exec'), scope)

DEFAULT = {'expert_layer_offset': 0, 'expert_layer_period': 2,
           'num_local_experts': 2, 'num_experts': 2}

def plain(value):
    return value.data if isinstance(value, Tensor) else value

def run(hparams, blocks, steps):
    model = scope['JambaModel'](hparams, blocks)
    answers = []
    for step in steps:
        try:
            outputs = [(name, plain(data)) for name, data in
                       model.modify_tensors(Tensor(step['data']), step['name'], step['bid'])]
            pending = None if model._experts is None else [
                [(name, plain(data)) for name, data in bucket.items()]
                for bucket in model._experts]
            answers.append({'outputs': outputs, 'pending': pending})
        except Exception as exc:
            answers.append({'error': f'{type(exc).__name__}: {exc}'})
            break
    return answers

cases = []
def add(label, steps, hparams=None, blocks=4):
    hparams = dict(DEFAULT, **(hparams or {}))
    cases.append({'label': label, 'hparams': hparams, 'blocks': blocks,
                  'steps': steps, 'expected': run(hparams, blocks, steps)})

def step(name, bid, data): return {'name': name, 'bid': bid, 'data': data}

def tensor_data(rng):
    values = [rng.randrange(-4, 5) for _ in range(rng.randrange(1, 5))]
    return rng.choice([values, [values], [[values]], [[values[0]], [values[-1]]],
                       values[0]])

add('ordinary-attention', [step('model.layers.1.self_attn.q_proj.weight', 1, [[1, 2], [3, 4]])])
add('mini-jamba-collapse', [step('model.layers.1.feed_forward.experts.0.down_proj.weight', 1, [[1]])])
add('conv-squeeze', [step('model.layers.1.mamba.conv1d.weight', 1, [[[1, 2, 3]]])])
add('a-log-transform', [step('model.layers.1.mamba.A_log', 1, [[0.0, 1.0]])])
add('expert-collection', [
    step(f'model.layers.0.moe.experts.{x}.{p}_proj.weight', 0, [[x + i for i in range(2)]])
    for p in ('down', 'gate', 'up') for x in range(2)])
add('incomplete-expert-collection', [step('model.layers.0.moe.experts.0.down_proj.weight', 0, [1])])
add('overwrite-expert-key', [
    step('model.layers.0.moe.experts.0.down_proj.weight', 0, [1]),
    step('model.layers.0.moe.experts.0.down_proj.weight', 0, [9])])
add('period-nonzero-expert-name-collapse',
    [step('model.layers.1.moe.experts.0.down_proj.weight', 1, [1])])
add('zero-period-raises', [step('model.layers.1.moe.experts.0.down_proj.weight', 1, [1])],
    {'expert_layer_period': 0})
add('expert-without-block-raises',
    [step('model.layers.0.moe.experts.0.down_proj.weight', None, [1])])
add('ordinary-without-block', [step('model.embed_tokens.weight', None, [[1, 2], [3, 4]])])
add('one-expert-completes', [
    step(f'model.layers.0.feed_forward.experts.0.{p}_proj.weight', 0, [i, i + 1])
    for i, p in enumerate(('down', 'gate', 'up'))], {'num_local_experts': 1})

rng = random.Random(0xB13726)
for seed in range(32):
    rng.seed(0xB13726 + seed)
    for index in range(32):
        blocks = rng.randrange(1, 7)
        experts = rng.randrange(1, 4)
        period = rng.randrange(1, 4)
        offset = rng.randrange(0, 3)
        hparams = {'num_local_experts': experts, 'expert_layer_offset': offset,
                   'expert_layer_period': period}
        choices = []
        for bid in range(blocks):
            if (bid - offset) % period == 0:
                for expert in range(experts):
                    for projection in ('down', 'gate', 'up'):
                        choices.append(step(f'model.layers.{bid}.feed_forward.experts.{expert}.'
                                            f'{projection}_proj.weight', bid,
                                            [[rng.randrange(-4, 5), rng.randrange(-4, 5)]]))
            else:
                choices.append(step(f'model.layers.{bid}.feed_forward.experts.0.down_proj.weight',
                                    bid, [[rng.randrange(-4, 5)]]))
        for _ in range(rng.randrange(1, 5)):
            bid = rng.randrange(blocks)
            name = rng.choice([
                f'model.layers.{bid}.self_attn.o_proj.weight',
                f'model.layers.{bid}.mamba.conv1d.weight',
                f'model.layers.{bid}.mamba.A_log',
            ])
            choices.append(step(name, bid, tensor_data(rng)))
        if rng.randrange(4) == 0:
            choices.append(step('model.embed_tokens.weight', None, tensor_data(rng)))
        rng.shuffle(choices)
        add(f'random-{seed}-{index}', choices, hparams, blocks)

out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} Jamba modify cases from b13726 source')
