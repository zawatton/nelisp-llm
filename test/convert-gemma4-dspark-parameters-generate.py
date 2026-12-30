#!/usr/bin/env python3
"""Execute b13726 Gemma4DSparkModel.set_gguf_parameters on varied configs.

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
             if isinstance(node, ast.ClassDef) and node.name == 'Gemma4DSparkModel')
method = next(node for node in klass.body
              if isinstance(node, ast.FunctionDef) and node.name == 'set_gguf_parameters')
for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    arg.annotation = None
method.returns = None
stub = ast.parse('''
class DFlashModel:
    def __init__(self, hparams, dflash_config, model_tensor_names):
        self.hparams = hparams
        self.dflash_config = dflash_config
        self.model_tensors = {name: None for name in model_tensor_names}
        self.gguf_writer = Writer()
    def set_gguf_parameters(self):
        pass
class Gemma4DSparkModel(DFlashModel):
    pass
''')
stub.body[1].body = [method]

class Writer:
    def __init__(self):
        self.calls = []
    def __getattr__(self, name):
        def record(*args): self.calls.append([name, *args])
        return record

scope = {'Writer': Writer}
exec(compile(ast.fix_missing_locations(stub), str(source), 'exec'), scope)

def execute(case):
    model = scope['Gemma4DSparkModel'](case['hparams'], case['dflash_config'],
                                       case['model_tensor_names'])
    try:
        model.set_gguf_parameters()
        return {'calls': model.gguf_writer.calls}
    except Exception as error:
        return {'error': f'{type(error).__name__}: {error}'}

def base_case(label):
    return {'label': label,
            'hparams': {'global_head_dim': 128, 'num_global_key_value_heads': 2,
                        'hidden_size': 256},
            'dflash_config': {'target_layer_ids': [0, 2]},
            'model_tensor_names': ['model.layers.0.self_attn.q_proj.weight']}

cases = [base_case('base-defaults')]
case = base_case('confidence-head')
case['model_tensor_names'].append('model.confidence_head.proj.weight')
cases.append(case)
case = base_case('hparam-target-layer-fallback')
del case['dflash_config']['target_layer_ids']
case['hparams']['target_layer_ids'] = [0]
cases.append(case)
for label, config in [('missing-target-layers', {}), ('null-target-layers', {'target_layer_ids': None}),
                      ('empty-target-layers', {'target_layer_ids': []})]:
    case = base_case(label)
    case['dflash_config'] = config
    cases.append(case)
case = base_case('reject-logit-softcap')
case['hparams']['final_logit_softcapping'] = 1.0
cases.append(case)
for label, config in [('swa-positive', {'target_layer_ids': [0], 'use_swa': True,
                                        'swa_window_size': 64}),
                      ('swa-zero', {'target_layer_ids': [0], 'use_swa': True,
                                    'swa_window_size': 0}),
                      ('swa-negative', {'target_layer_ids': [0], 'use_swa': True,
                                        'swa_window_size': -1}),
                      ('swa-missing-window', {'target_layer_ids': [0], 'use_swa': True})]:
    case = base_case(label)
    case['dflash_config'] = config
    cases.append(case)

for seed in range(64):
    rng = random.Random(0xD5A4C + seed)
    for index in range(16):
        case = base_case(f'random-{seed}-{index}')
        hp, config = case['hparams'], case['dflash_config']
        hp['global_head_dim'] = rng.choice([32, 64, 96, 128, '128'])
        hp['num_global_key_value_heads'] = rng.choice([1, 2, 4, 8])
        hp['hidden_size'] = rng.choice([64, 128, 256, 512, 1024])
        hp['sample_from_anchor'] = rng.choice([True, False])
        config['target_layer_ids'] = rng.choice([[0], [0, 1], [1, 3, 5]])
        if rng.random() < .3:
            case['model_tensor_names'].append(f'model.layers.{index}.confidence_head.proj.weight')
        if rng.random() < .2:
            hp['final_logit_softcapping'] = rng.choice([0, 1.0])
        if rng.random() < .3:
            config['use_swa'] = True
            if rng.random() < .75:
                config['swa_window_size'] = rng.choice([-1, 0, 1, 32, 64, 128])
        cases.append(case)

for case in cases:
    case['expected'] = execute(case)
Path(sys.argv[1]).write_text(json.dumps(cases), encoding='utf-8')
print(f'generated {len(cases)} Gemma4 DSpark parameter cases from b13726')
