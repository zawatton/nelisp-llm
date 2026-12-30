#!/usr/bin/env python3
"""Execute b13726 JanusProVisionModel.modify_tensors for parity cases.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import gguf

source = Path('/tmp/llama-ref/src/conversion/januspro.py')
base_source = Path('/tmp/llama-ref/src/conversion/base.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
base_tree = ast.parse(base_source.read_text(encoding='utf-8'), filename=str(base_source))
vision = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'JanusProVisionModel')
model_base = next(n for n in base_tree.body if isinstance(n, ast.ClassDef) and n.name == 'ModelBase')
methods = []
for owner, name in ((model_base, 'map_tensor_name'), (model_base, 'modify_tensors'),
                    (vision, '_map_aligner_tensor'), (vision, 'modify_tensors')):
    method = next(n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == name)
    method.decorator_list = []
    for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
        arg.annotation = None
    method.returns = None
    methods.append(method)
base_node = ast.ClassDef(name='StubModelBase', bases=[ast.Name(id='object', ctx=ast.Load())],
                         keywords=[], body=methods[:2], decorator_list=[])
child_node = ast.ClassDef(name='JanusProVisionModel', bases=[ast.Name(id='StubMmprojModel', ctx=ast.Load())],
                          keywords=[], body=methods[2:], decorator_list=[])
child_node.bases = [ast.Name(id='StubModelBase', ctx=ast.Load())]
scope = {'gguf': gguf}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base_node, child_node], type_ignores=[])),
             str(source), 'exec'), scope)

class TensorMap:
    def __init__(self, mapping): self.mapping = mapping
    def get_name(self, key, try_suffixes=('.weight', '.bias')):
        if key in self.mapping: return self.mapping[key][1]
        for suffix in try_suffixes:
            if key.endswith(suffix) and key[:-len(suffix)] in self.mapping:
                return self.mapping[key[:-len(suffix)]][1] + suffix
        return None

reference_map = gguf.get_tensor_name_map(gguf.MODEL_ARCH.MMPROJ, 8)
mapping = reference_map.mapping
sentinel = object()
def execute(name, bid):
    model = scope['JanusProVisionModel']()
    model.tensor_map = TensorMap(mapping)
    model.fuse_gate_up_exps = False
    model.fuse_qkv = False
    model.format_tensor_name = lambda key, layer, suffix='.weight': f'mm.{layer}' + suffix
    try:
        result = list(model.modify_tensors(sentinel, name, bid))
    except Exception as exc:
        return {'error': f'{type(exc).__name__}: {exc}'}
    return {'output': [[new_name, data is sentinel] for new_name, data in result]}

cases = []
def add(label, name, bid=None):
    cases.append({'label': label, 'name': name, 'bid': bid, 'expected': execute(name, bid)})

for name in ('model.aligner.fc1.weight', 'aligner.fc1.bias',
             'model.aligner.hidden_layers.0.weight', 'aligner.hidden_layers.2.bias',
             'aligner.hidden_layers.x.weight', 'model.aligner.hidden_layers.1'):
    add('aligner-' + name, name)
for name in ('model.vision_model.embeddings.patch_embedding.weight',
             'model.vision_model.embeddings.class_embedding',
             'vision_model.encoder.layers.1.self_attn.q_proj.weight',
             'model.vision_model.encoder.layers.1.mlp.fc1.bias',
             'model.vision_model.unknown.weight', 'vision_model.bad.tensor'):
    add('vision-' + name, name, 1)
for name in ('model.layers.0.weight', 'model.alignerX.fc1.weight',
             'vision_tower.encoder.weight', 'generation_head.proj.weight'):
    add('ignored-' + name, name)

vision_names = [key for key in mapping if key.startswith(('model.vision_model.', 'vision_model.'))]
rng = random.Random(0xB13726)
for seed in range(32):
    rng.seed(0xB13726 + seed)
    for index in range(40):
        shape = rng.choice(['aligned', 'vision', 'unknown'])
        if shape == 'aligned':
            prefix = rng.choice(['model.aligner.', 'aligner.'])
            body = rng.choice(['fc1.weight', 'fc1.bias',
                               f'hidden_layers.{rng.randrange(0, 8)}.weight',
                               'hidden_layers.bad.bias', 'other.weight'])
            name = prefix + body
        elif shape == 'vision':
            base = rng.choice(vision_names)
            name = base + rng.choice(['.weight', '.bias'])
        else:
            name = rng.choice(['model.layers.0.weight', 'vision_tower.foo.weight',
                               'model.vision_model.unknown.weight', 'aligner.other.weight'])
        add(f'random-{seed}-{index}', name, rng.randrange(0, 8))

out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} Janus-Pro modify cases from b13726 source')
