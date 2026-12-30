#!/usr/bin/env python3
"""Execute b13726 ModelBase.add_hadamard_metadata on generated manifests.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.
"""
import ast
import io
import json
import random
import sys
import types
from pathlib import Path

import gguf

ROOT = Path('/tmp/llama-ref/src/conversion')
TREE = ast.parse((ROOT / 'base.py').read_text(encoding='utf-8'))
BASE = next(n for n in TREE.body if isinstance(n, ast.ClassDef) and n.name == 'ModelBase')
METHOD = next(n for n in BASE.body if isinstance(n, ast.FunctionDef)
              and n.name == 'add_hadamard_metadata')
METHOD.decorator_list = []
for arg in (*METHOD.args.posonlyargs, *METHOD.args.args, *METHOD.args.kwonlyargs):
    arg.annotation = None
METHOD.returns = None

class Writer:
    def __init__(self): self.calls = []
    def __getattr__(self, name):
        def add(*args): self.calls.append([name, *args])
        return add

class ManifestPath:
    def __init__(self, manifest): self.manifest = manifest
    def __str__(self): return '/tmp/model/hadamard_packing.json'
    def is_file(self): return self.manifest is not None
    def open(self, *args, **kwargs): return io.StringIO(json.dumps(self.manifest))

class ModelDir:
    def __init__(self, manifest): self.manifest = manifest
    def __truediv__(self, _): return ManifestPath(self.manifest)

class FakeBase:
    def filter_tensors(self, item):
        name, gen = item
        name = name.replace('e_score_correction_bias', 'e_score_correction.bias')
        name = name.replace('language_model.', '')
        return name, gen
    def map_tensor_name(self, name):
        mapped = self.tensor_map.get_name(name, try_suffixes=('.weight', '.bias'))
        if mapped is None: raise ValueError(f'Can not map tensor {name!r}')
        return mapped
    def format_tensor_name(self, key, bid=None, suffix='.weight'):
        if key not in gguf.MODEL_TENSORS[self.model_arch]:
            raise ValueError(f'Missing {key!r} for MODEL_TENSORS of {self.model_arch!r}')
        name = gguf.TENSOR_NAMES[key]
        if '{bid}' in name:
            assert bid is not None
            name = name.format(bid=bid)
        return name + suffix

class Scope:
    pass

scope = {'gguf': gguf, 'json': json, 're': __import__('re'),
         'torch': types.SimpleNamespace(empty=lambda *_: None),
         'logger': types.SimpleNamespace(info=lambda *_: None)}
namespace = ast.Module(body=[METHOD], type_ignores=[])
exec(compile(ast.fix_missing_locations(namespace), str(ROOT / 'base.py'), 'exec'), scope)
FakeBase.add_hadamard_metadata = scope['add_hadamard_metadata']

def execute(case):
    model = FakeBase()
    model.model_arch = gguf.MODEL_ARCH[case.get('architecture', 'LLAMA')]
    model.tensor_map = gguf.get_tensor_name_map(model.model_arch, 4)
    model._fusable_qkv_weight_layers = set(case.get('qkv_layers', []))
    model.hparams = case.get('hparams', {})
    model.model_tensors = {name: None for name in case.get('model_tensor_names', [])}
    model._hadamard_gdn_v_grouped = case.get('gdn_v_grouped', False)
    model.gguf_writer = Writer()
    model.dir_model = ModelDir(case.get('manifest'))
    try:
        model.add_hadamard_metadata()
    except Exception as exc:
        return {'error': f'{type(exc).__name__}: {exc}'}
    return {'operations': model.gguf_writer.calls}

cases = []
def add(label, manifest, **kwargs):
    case = {'label': label, 'manifest': manifest, **kwargs}
    case['expected'] = execute(case)
    cases.append(case)

def base_manifest(schema=1, **extra):
    value = {'schema_version': schema, 'kind': 'hadamard-weight-fold',
             'status': 'requires-matching-runtime',
             'transform': {'block_size': 2,
                           'name': 'normalized-signed-sylvester-walsh-hadamard',
                           'sign_mode': 'identity'},
             'tensors': [{'name': 'model.layers.0.self_attn.q_proj.weight', 'axis': -1}]}
    value.update(extra)
    return value

add('missing-manifest', None)
add('valid-identity-q', base_manifest())
add('valid-schema-2', base_manifest(2, tensors=[
    {'name': 'model.layers.0.self_attn.k_proj.weight', 'axis': -1}]))
add('valid-python-bool-schema-one', base_manifest(True))
add('valid-python-bool-block-one', base_manifest(
    transform={'block_size': True,
               'name': 'normalized-signed-sylvester-walsh-hadamard',
               'sign_mode': 'identity'}))
add('valid-base-filter-language-model', base_manifest(tensors=[
    {'name': 'language_model.model.layers.0.self_attn.q_proj.weight', 'axis': -1}]))
add('valid-explicit-signs', base_manifest(
    transform={'block_size': 2, 'name': 'normalized-signed-sylvester-walsh-hadamard',
               'sign_mode': 'explicit'}, signs={'2': [1, -1], '4': [-1, 1, 1, -1]},
    tensors=[{'name': 'model.layers.0.self_attn.v_proj.weight', 'axis': -1}]))
add('valid-schema-3-tied', base_manifest(3, tied_output=True,
    transform={'block_size': 2, 'name': 'normalized-signed-sylvester-walsh-hadamard',
               'sign_mode': 'identity'},
    tensors=[{'name': 'model.embed_tokens.weight', 'axis': -1,
              'role': 'inverse-after-lookup'}]),
    hparams={'tie_word_embeddings': True})
add('tied-output-separate-head', base_manifest(3, tied_output=True,
    transform={'block_size': 2, 'name': 'normalized-signed-sylvester-walsh-hadamard',
               'sign_mode': 'identity'},
    tensors=[{'name': 'model.embed_tokens.weight', 'axis': -1,
              'role': 'inverse-after-lookup'}]),
    hparams={'tie_word_embeddings': True}, model_tensor_names=['lm_head.weight'])
add('old-schema-tied-latent', base_manifest(2,
    tensors=[{'name': 'model.embed_tokens.weight', 'axis': -1,
              'role': 'inverse-after-lookup'}]),
    hparams={'tie_word_embeddings': True})
add('qkv-all-fused', base_manifest(tensors=[
    {'name': f'model.layers.0.self_attn.{part}_proj.weight', 'axis': -1}
    for part in ('q', 'k', 'v')]), qkv_layers=[0])
add('qkv-partial-fused', base_manifest(tensors=[
    {'name': 'model.layers.0.self_attn.q_proj.weight', 'axis': -1}]), qkv_layers=[0])
add('gdn-grouped', base_manifest(), gdn_v_grouped=True)

bad = [
    ('schema-zero', {'schema_version': 0}), ('wrong-kind', {'kind': 'wrong'}),
    ('wrong-status', {'status': 'ready'}),
    ('missing-transform', {'transform': None}),
    ('zero-block', {'transform': {'block_size': 0}}),
    ('nonpower-block', {'transform': {'block_size': 3}}),
    ('wrong-transform-name', {'transform': {'name': 'other'}}),
    ('bad-sign-mode', {'transform': {'sign_mode': 'random'}}),
    ('missing-explicit-signs', {'transform': {'sign_mode': 'explicit'}}),
    ('bad-sign-width', {'transform': {'sign_mode': 'explicit'}, 'signs': {'3': [1, 1, 1]}}),
    ('bad-sign-vector', {'transform': {'sign_mode': 'explicit'}, 'signs': {'2': [1, 0]}}),
    ('empty-tensors', {'tensors': []}),
    ('unsupported-arch', {'architecture': 'BERT'}),
    ('bad-record-axis', {'tensors': [{'name': 'model.layers.0.self_attn.q_proj.weight', 'axis': 0}]}),
    ('bad-role', {'tensors': [{'name': 'model.layers.0.self_attn.q_proj.weight', 'axis': -1, 'role': 'other'}]}),
    ('bad-map-kind', {'tensors': [{'name': 'model.layers.0.self_attn.q_proj.bias', 'axis': -1}]}),
    ('unknown-source-name', {'tensors': [{'name': 'nothing.here.weight', 'axis': -1}]}),
    ('inverse-non-embedding', {'tensors': [{'name': 'model.layers.0.self_attn.q_proj.weight', 'axis': -1,
                                             'role': 'inverse-after-lookup'}]}),
    ('schema-three-forbidden-untied', {'schema': 3}),
    ('schema-one-tied-flag', {'schema': 1, 'tied_output': True}),
]
for label, changes in bad:
    opts = {}
    data = base_manifest()
    schema = changes.pop('schema', 1)
    if 'architecture' in changes: opts['architecture'] = changes.pop('architecture')
    if 'tied_output' in changes: data['tied_output'] = changes.pop('tied_output')
    data['schema_version'] = schema
    for key, value in changes.items(): data[key] = value
    add(label, data, **opts)

rng = random.Random(0xB13726)
parts = ('q', 'k', 'v', 'o')
for seed in range(24):
    rng.seed(0xB13726 + seed)
    for index in range(48):
        count = rng.randint(1, 5)
        tensors = []
        for _ in range(count):
            layer = rng.randrange(4)
            proj = rng.choice(parts)
            role = rng.choice(['fold-before-matmul', 'fold-before-matmul', 'inverse-after-lookup'])
            name = ('model.embed_tokens.weight' if role == 'inverse-after-lookup'
                    else f'model.layers.{layer}.self_attn.{proj}_proj.weight')
            tensors.append({'name': name, 'axis': -1, 'role': role})
        schema = rng.choice([1, 2, 1, 2])
        manifest = base_manifest(schema, tensors=tensors)
        if rng.randrange(3) == 0:
            manifest['transform']['sign_mode'] = 'explicit'
            manifest['signs'] = {'2': [rng.choice([-1, 1]), rng.choice([-1, 1])]}
        add(f'random-{seed}-{index}', manifest,
            qkv_layers=([0] if rng.randrange(2) else []),
            hparams={'tie_word_embeddings': bool(rng.randrange(2))})

out = Path(sys.argv[1])
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} Hadamard metadata cases from b13726 source')
