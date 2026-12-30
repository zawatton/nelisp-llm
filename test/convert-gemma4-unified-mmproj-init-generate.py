#!/usr/bin/env python3
"""Execute b13726 Gemma4UnifiedVisionAudioModel.__init__ hparam pass.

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
             if isinstance(node, ast.ClassDef) and node.name == 'Gemma4UnifiedVisionAudioModel')
method = next(node for node in klass.body
              if isinstance(node, ast.FunctionDef) and node.name == '__init__')
for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    arg.annotation = None
method.returns = None
stub = ast.parse('''
class Gemma4VisionAudioModel:
    def __init__(self, vision_hparams, audio_hparams):
        self.hparams_vision = vision_hparams
        self.hparams_audio = audio_hparams
class Gemma4UnifiedVisionAudioModel(Gemma4VisionAudioModel):
    pass
''')
stub.body[1].body = [method]
scope = {}
exec(compile(ast.fix_missing_locations(stub), str(source), 'exec'), scope)

def execute(case):
    model = scope['Gemma4UnifiedVisionAudioModel'](case['vision_hparams'], case['audio_hparams'])
    return {'vision_hparams': model.hparams_vision, 'audio_hparams': model.hparams_audio}

cases = [
    {'label': 'base', 'vision_hparams': {'mm_embed_dim': 1024, 'patch_size': 14},
     'audio_hparams': {'audio_embed_dim': 768, 'input_feat_size': 80}},
    {'label': 'vision-null', 'vision_hparams': None, 'audio_hparams': {}},
    {'label': 'audio-null', 'vision_hparams': {'mm_embed_dim': 1024}, 'audio_hparams': None},
    {'label': 'missing-mm-embed', 'vision_hparams': {}, 'audio_hparams': {'audio_embed_dim': 64}},
    {'label': 'missing-audio-embed', 'vision_hparams': {'mm_embed_dim': 512}, 'audio_hparams': {}},
]
for seed in range(64):
    rng = random.Random(0xB13726 + seed)
    for index in range(16):
        vision = {'mm_embed_dim': rng.choice([64, 128, 512, 1024, 2048]),
                  'patch_size': rng.choice([8, 14, 16])}
        audio = {'audio_embed_dim': rng.choice([64, 128, 256, 768]),
                 'input_feat_size': rng.choice([64, 80, 96, 128])}
        if rng.random() < .3: vision['hidden_size'] = rng.randrange(1, 1000)
        if rng.random() < .3: audio['hidden_size'] = rng.randrange(1, 1000)
        cases.append({'label': f'random-{seed}-{index}', 'vision_hparams': vision,
                      'audio_hparams': audio})
for case in cases:
    try:
        case['expected'] = execute(case)
    except Exception as error:
        case['expected'] = {'error': f'{type(error).__name__}: {error}'}
Path(sys.argv[1]).write_text(json.dumps(cases), encoding='utf-8')
print(f'generated {len(cases)} Gemma4 Unified vision/audio init cases from b13726')
