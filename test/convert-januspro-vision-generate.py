#!/usr/bin/env python3
"""Execute b13726 Janus-Pro mmproj parameter setters for parity cases.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

source = Path('/tmp/llama-ref/src/conversion/januspro.py')
base_source = Path('/tmp/llama-ref/src/conversion/base.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
base_tree = ast.parse(base_source.read_text(encoding='utf-8'), filename=str(base_source))
vision = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'JanusProVisionModel')
mmproj = next(n for n in base_tree.body if isinstance(n, ast.ClassDef) and n.name == 'MmprojModel')
methods = []
for owner, name in ((mmproj, 'set_gguf_parameters'), (mmproj, 'find_vparam'),
                    (mmproj, 'find_aparam'), (mmproj, '_find_param'),
                    (vision, 'set_gguf_parameters')):
    method = next(n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == name)
    method.decorator_list = []
    for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
        arg.annotation = None
    method.returns = None
    methods.append(method)
base_node = ast.ClassDef(name='StubMmprojModel', bases=[ast.Name(id='object', ctx=ast.Load())],
                         keywords=[], body=methods[:4], decorator_list=[])
child_node = ast.ClassDef(name='JanusProVisionModel', bases=[ast.Name(id='StubMmprojModel', ctx=ast.Load())],
                          keywords=[], body=[methods[4]], decorator_list=[])
scope = {'gguf': SimpleNamespace(VisionProjectorType=SimpleNamespace(JANUS_PRO='janus_pro'))}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base_node, child_node], type_ignores=[])),
             str(source), 'exec'), scope)

class Writer:
    def __init__(self): self.calls = []
    def __getattr__(self, name):
        def add(*args): self.calls.append([name, *args])
        return add

def execute(case):
    model = scope['JanusProVisionModel']()
    model.hparams_vision = case['vision_hparams']
    model.hparams_audio = None
    model.has_vision_encoder = True
    model.has_audio_encoder = False
    model.ftype = case['file_type']
    model.n_embd_text = case['n_embd_text']
    model.n_block_keys = ['num_hidden_layers', 'num_layers']
    model.is_mistral_format = False
    model.preprocessor_config = case['preprocessor_config']
    model.gguf_writer = Writer()
    try: model.set_gguf_parameters()
    except Exception as exc: return {'error': f'{type(exc).__name__}: {exc}'}
    return {'operations': model.gguf_writer.calls}

cases = []
base = {'image_size': 384, 'patch_size': 14, 'hidden_size': 1024,
        'intermediate_size': 4096, 'num_hidden_layers': 24,
        'num_attention_heads': 16}
processor = {'image_mean': [0.5, 0.5, 0.5], 'image_std': [0.25, 0.25, 0.25]}
def add(label, hparams, preprocessor=processor, n_embd_text=2048, file_type='MOSTLY_F16'):
    case = {'label': label, 'vision_hparams': hparams,
            'preprocessor_config': preprocessor, 'n_embd_text': n_embd_text,
            'file_type': file_type}
    case['expected'] = execute(case)
    cases.append(case)

add('default-activation', dict(base))
add('gelu-activation', {**base, 'hidden_act': 'gelu'})
add('casefolded-gelu', {**base, 'hidden_act': 'GELU'})
add('silu-activation', {**base, 'hidden_act': 'silu'})
add('casefolded-silu', {**base, 'hidden_act': 'SiLU'})
add('unsupported-activation', {**base, 'hidden_act': 'relu'})
add('null-activation', {**base, 'hidden_act': None})
add('epsilon-default', dict(base))
add('epsilon-null', {**base, 'layer_norm_eps': None})
add('epsilon-zero', {**base, 'layer_norm_eps': 0.0})
add('missing-image-mean', dict(base), {'image_std': processor['image_std']})
add('missing-image-std', dict(base), {'image_mean': processor['image_mean']})

for seed in range(32):
    rng = random.Random(0xB13726 + seed)
    for index in range(40):
        h = {'image_size': rng.choice([224, 336, 384, 448, 512]),
             'patch_size': rng.choice([8, 14, 16, 32]),
             'hidden_size': rng.choice([256, 512, 768, 1024, 1280]),
             'intermediate_size': rng.choice([1024, 2048, 3072, 4096, 5120]),
             'num_hidden_layers': rng.randrange(1, 48),
             'num_attention_heads': rng.choice([4, 8, 12, 16, 24, 32]),
             'hidden_act': rng.choice(['gelu', 'GELU', 'silu', 'SiLU', 'relu', '', None]),
             'layer_norm_eps': rng.choice([None, 0.0, 1e-6, 1e-5, 1e-4])}
        p = {'image_mean': [rng.random() for _ in range(3)],
             'image_std': [rng.random() for _ in range(3)]}
        add(f'random-{seed}-{index}', h, p, rng.choice([256, 512, 1024, 2048]),
            rng.choice(['ALL_F32', 'MOSTLY_F16', 'MOSTLY_BF16']))

out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} Janus-Pro vision parameter cases from b13726 source')
