#!/usr/bin/env python3
"""Execute b13726 Gemma4VisionAudioModel tensor predicates/quant policy.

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
methods = [next(node for node in klass.body
                if isinstance(node, ast.FunctionDef) and node.name == name)
           for name in ('is_audio_tensor', 'tensor_force_quant')]
for method in methods:
    for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
        arg.annotation = None
    method.returns = None
stub = ast.parse('''
class MmprojModel:
    def tensor_force_quant(self, name, new_name, bid, n_dims):
        return 'PARENT'
class Gemma4VisionAudioModel(MmprojModel):
    pass
''')
stub.body[1].body = methods
class QuantTypes:
    F32 = 'F32'
class GGUF:
    GGMLQuantizationType = QuantTypes
scope = {'gguf': GGUF}
exec(compile(ast.fix_missing_locations(stub), str(source), 'exec'), scope)

def execute(case):
    model = scope['Gemma4VisionAudioModel']()
    return {'is_audio': model.is_audio_tensor(case['name']),
            'force_quant': model.tensor_force_quant(case['name'], case['new_name'],
                                                    case['bid'], case['n_dims'])}

names = ['model.audio_tower.encoder.conv.weight', 'audio_tower.proj.bias',
         'model.embed_audio.input.weight', 'model.audio_tower.block._conv.weight',
         'model.vision_tower.encoder.position_embedding_table',
         'model.text.position_embedding_table', 'model.audio_tower.block._conv.bias',
         'model.audio_tower.block.linear.weight', 'ordinary.weight']
cases = [{'label': f'hand-{index}', 'name': name, 'new_name': name,
          'bid': index, 'n_dims': 2} for index, name in enumerate(names)]
prefixes = ['', 'model.', 'audio.', 'model.audio_tower.', 'embed_audio.', 'vision_tower.']
middles = ['encoder.conv.weight', 'block._conv.weight', 'block._conv.bias',
           'position_embedding_table', 'linear.weight', 'projection.weight']
for seed in range(64):
    rng = random.Random(0xB13726 + seed)
    for index in range(16):
        name = rng.choice(prefixes) + rng.choice(middles)
        cases.append({'label': f'random-{seed}-{index}', 'name': name,
                      'new_name': f'gguf.{index}', 'bid': rng.choice([None, index]),
                      'n_dims': rng.randrange(0, 5)})
for case in cases:
    case['expected'] = execute(case)
Path(sys.argv[1]).write_text(json.dumps(cases), encoding='utf-8')
print(f'generated {len(cases)} Gemma4 vision/audio force-quant cases from b13726')
