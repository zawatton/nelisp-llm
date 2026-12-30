#!/usr/bin/env python3
"""Execute b13726 Gemma3VisionModel parameter setup.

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
mmproj = next(n for n in base_tree.body if isinstance(n, ast.ClassDef)
              and n.name == 'MmprojModel')
vision = next(n for n in gemma_tree.body if isinstance(n, ast.ClassDef)
              and n.name == 'Gemma3VisionModel')
methods = []
for name in ('_find_param', 'find_vparam', 'set_gguf_parameters'):
    methods.append(next(n for n in mmproj.body if isinstance(n, ast.FunctionDef)
                        and n.name == name))
gemma_set = next(n for n in vision.body if isinstance(n, ast.FunctionDef)
                 and n.name == 'set_gguf_parameters')
for node in (*methods, gemma_set):
    node.decorator_list = []
    for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
        arg.annotation = None
    node.returns = None

class Writer:
    def __init__(self): self.calls = []
    def __getattr__(self, name):
        def add(*args): self.calls.append([name, *args])
        return add

class Logger:
    @staticmethod
    def info(*_args): pass

mmproj_node = ast.ClassDef(name='MmprojModel', bases=[], keywords=[],
                           body=[ast.Assign(targets=[ast.Name(id='n_block_keys', ctx=ast.Store())],
                                            value=ast.List(elts=[ast.Constant(value=k) for k in
                                                ['n_layers', 'num_hidden_layers', 'n_layer',
                                                 'num_layers', 'depth', 'layers',
                                                 'encoder_layers', 'vt_num_hidden_layers']],
                                                ctx=ast.Load())), *methods], decorator_list=[])
vision_node = ast.ClassDef(name='Gemma3VisionModel',
                           bases=[ast.Name(id='MmprojModel', ctx=ast.Load())],
                           keywords=[], body=[gemma_set], decorator_list=[])
scope = {'gguf': gguf, 'logger': Logger}
exec(compile(ast.fix_missing_locations(ast.Module(
    body=[mmproj_node, vision_node], type_ignores=[])),
    str(conversion / 'gemma.py'), 'exec'), scope)

def execute(case):
    model = scope['Gemma3VisionModel']()
    model.ftype = gguf.LlamaFileType(case['file_type'])
    model.has_vision_encoder, model.has_audio_encoder = True, False
    model.is_mistral_format = False
    model.hparams = case['hparams']
    model.hparams_vision = case['hparams']
    model.hparams_audio = None
    model.n_embd_text = case['n_embd_text']
    model.block_count = case['block_count']
    model.preprocessor_config = case['preprocessor_config']
    model.gguf_writer = Writer()
    try:
        model.set_gguf_parameters()
    except Exception as error:
        return {'error': f'{type(error).__name__}: {error}'}
    return {'calls': model.gguf_writer.calls}

cases = []
def add(label, *, size=224, patch=14, seq=None, eps=1e-6,
        mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), hparams=None):
    hp = {'image_size': size, 'patch_size': patch, 'hidden_size': 32,
          'intermediate_size': 64, 'num_hidden_layers': 2,
          'num_attention_heads': 4, 'layer_norm_eps': eps}
    if hparams: hp.update(hparams)
    pre = {'image_mean': mean, 'image_std': std}
    if seq is not None: pre['image_seq_length'] = seq
    case = {'label': label, 'hparams': hp, 'preprocessor_config': pre,
            'n_embd_text': 128, 'block_count': 2,
            'file_type': int(gguf.LlamaFileType.MOSTLY_F16)}
    case['expected'] = execute(case)
    cases.append(case)

add('default-sequence')
add('scale-four-is-omitted', seq=16)
add('scale-one-emitted', seq=256)
add('zero-scale-omitted', size=14, patch=14, seq=256)
add('nondefault-epsilon', eps=0.0002)
add('null-epsilon', eps=None)
add('null-image-seq', seq=None, hparams={'image_size': 224})
add('zero-image-seq-division', size=224, patch=14, seq=0)
add('missing-image-size', hparams={'patch_size': 14})
add('missing-patch-size', hparams={'image_size': 224})
add('missing-image-mean', mean=None)
add('missing-image-std', std=None)

for seed in range(128):
    rng = random.Random(0xB13726 + seed)
    for index in range(16):
        add(f'random-{seed}-{index}',
            size=rng.choice([14, 28, 56, 112, 224, 336, 448, 512]),
            patch=rng.choice([7, 8, 14, 16, 32]),
            seq=rng.choice([16, 49, 64, 196, 256, 576, 1024]),
            eps=rng.choice([None, 1e-6, 1e-5, 0.0001]),
            mean=rng.choice([[0.5, 0.5, 0.5], [0.0, 0.0, 0.0], [1.0, 0.5, 0.0]]),
            std=rng.choice([[0.5, 0.5, 0.5], [1.0, 1.0, 1.0], [0.25, 0.5, 0.75]]))

Path(sys.argv[1]).write_text(json.dumps(cases, ensure_ascii=True), encoding='utf-8')
print(f'generated {len(cases)} Gemma3 vision parameter cases from b13726 source')
