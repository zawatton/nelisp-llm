#!/usr/bin/env python3
"""Execute b13726 Gemma4VisionAudioModel.__init__ hparam edits.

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
              if isinstance(node, ast.FunctionDef) and node.name == '__init__')
for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    arg.annotation = None
method.returns = None
stub = ast.parse('''
class MmprojModel:
    def __init__(self, vision_hparams, audio_hparams):
        self.hparams_vision = vision_hparams
        self.hparams_audio = audio_hparams
class Gemma4VisionAudioModel(MmprojModel):
    has_audio_encoder = True
    pass
''')
stub.body[1].body = [ast.Assign(targets=[ast.Name(id='has_audio_encoder', ctx=ast.Store())],
                               value=ast.Constant(value=True)), method]
scope = {}
exec(compile(ast.fix_missing_locations(stub), str(source), 'exec'), scope)

def execute(case):
    model = None
    try:
        model = scope['Gemma4VisionAudioModel'](case['vision_hparams'], case['audio_hparams'])
        return {'vision_hparams': model.hparams_vision,
                'audio_hparams': model.hparams_audio,
                'has_audio_encoder': model.has_audio_encoder}
    except Exception as error:
        return {'error': f'{type(error).__name__}: {error}'}

cases = [
    {'label': 'audio-config', 'vision_hparams': {},
     'audio_hparams': {'input_feat_size': 80, 'hidden_size': 256}},
    {'label': 'audio-default-input', 'vision_hparams': {}, 'audio_hparams': {'hidden_size': 64}},
    {'label': 'audio-empty-disables', 'vision_hparams': {}, 'audio_hparams': {}},
    {'label': 'audio-null-disables', 'vision_hparams': {}, 'audio_hparams': None},
    {'label': 'vision-null', 'vision_hparams': None, 'audio_hparams': {}},
]
for seed in range(64):
    rng = random.Random(0xB13726 + seed)
    for index in range(16):
        audio = None if rng.random() < .2 else {}
        if audio is not None:
            if rng.random() < .7: audio['input_feat_size'] = rng.choice([64, 80, 96, 128])
            if rng.random() < .6: audio['hidden_size'] = rng.choice([32, 64, 128, 256, 512])
        vision = {'hidden_size': rng.choice([64, 128, 256, 512])}
        cases.append({'label': f'random-{seed}-{index}', 'vision_hparams': vision,
                      'audio_hparams': audio})
for case in cases:
    try:
        case['expected'] = execute(case)
    except Exception as error:
        case['expected'] = {'error': f'{type(error).__name__}: {error}'}
Path(sys.argv[1]).write_text(json.dumps(cases), encoding='utf-8')
print(f'generated {len(cases)} Gemma4 vision/audio init cases from b13726')
