#!/usr/bin/env python3
"""Execute b13726 Gemma4VisionAudioModel metadata on varied configs.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/gemma.py')
tree = ast.parse(source.read_text(encoding='utf-8'))
klass = next(node for node in tree.body
             if isinstance(node, ast.ClassDef) and node.name == 'Gemma4VisionAudioModel')
method = next(node for node in klass.body
              if isinstance(node, ast.FunctionDef) and node.name == 'set_gguf_parameters')
for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    arg.annotation = None
method.returns = None
stub = ast.parse('''
class MmprojModel:
    def set_gguf_parameters(self):
        pass
class Gemma4VisionAudioModel(MmprojModel):
    pass
''')
stub.body[1].body = [method]

class Projector:
    GEMMA4V = 'gemma4v'
    GEMMA4A = 'gemma4a'
class GGUF:
    VisionProjectorType = Projector
class Writer:
    def __init__(self): self.calls = []
    def __getattr__(self, name):
        def record(*args): self.calls.append([name, *args])
        return record

scope = {'gguf': GGUF, 'Writer': Writer}
exec(compile(ast.fix_missing_locations(stub), str(source), 'exec'), scope)

def execute(case):
    model = scope['Gemma4VisionAudioModel']()
    model.hparams_vision = case['vision_hparams']
    model.hparams_audio = case['audio_hparams']
    model.has_audio_encoder = case['has_audio_encoder']
    model.gguf_writer = Writer()
    try:
        model.set_gguf_parameters()
        return {'calls': model.gguf_writer.calls}
    except Exception as error:
        return {'error': f'{type(error).__name__}: {error}'}

cases = [
    {'label': 'vision-default-audio-disabled', 'vision_hparams': {}, 'audio_hparams': None,
     'has_audio_encoder': False},
    {'label': 'vision-eps-audio-enabled', 'vision_hparams': {'layer_norm_eps': 1e-5},
     'audio_hparams': {'feat_in': 80, 'layer_norm_eps': 1e-4}, 'has_audio_encoder': True},
    {'label': 'vision-null', 'vision_hparams': None, 'audio_hparams': None,
     'has_audio_encoder': False},
    {'label': 'audio-hparams-null', 'vision_hparams': {}, 'audio_hparams': None,
     'has_audio_encoder': True},
    {'label': 'audio-mel-missing', 'vision_hparams': {}, 'audio_hparams': {},
     'has_audio_encoder': True},
    {'label': 'bad-activation', 'vision_hparams': {'hidden_activation': 'silu'},
     'audio_hparams': None, 'has_audio_encoder': False},
]
for seed in range(64):
    rng = random.Random(0xB13726 + seed)
    for index in range(16):
        vision = {}
        audio = {'feat_in': rng.choice([64, 80, 96, 128])}
        if rng.random() < .7: vision['layer_norm_eps'] = rng.choice([1e-6, 1e-5, 1e-4])
        if rng.random() < .3: vision['hidden_activation'] = rng.choice(['gelu_pytorch_tanh', 'silu'])
        if rng.random() < .7: audio['layer_norm_eps'] = rng.choice([1e-6, 1e-5, 1e-4])
        cases.append({'label': f'random-{seed}-{index}', 'vision_hparams': vision,
                      'audio_hparams': audio, 'has_audio_encoder': rng.choice([True, False])})
for case in cases:
    case['expected'] = execute(case)
Path(sys.argv[1]).write_text(json.dumps(cases), encoding='utf-8')
print(f'generated {len(cases)} Gemma4 vision/audio metadata cases from b13726')
