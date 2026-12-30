#!/usr/bin/env python3
"""Execute b13726 Gemma4DSparkModel.__init__ validation on varied configs.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/gemma.py')
tree = ast.parse(source.read_text(encoding='utf-8'))
gemma4_dspark = next(node for node in tree.body
                     if isinstance(node, ast.ClassDef) and node.name == 'Gemma4DSparkModel')
init = next(node for node in gemma4_dspark.body
            if isinstance(node, ast.FunctionDef) and node.name == '__init__')
for arg in (*init.args.posonlyargs, *init.args.args, *init.args.kwonlyargs):
    arg.annotation = None
init.returns = None
stub = ast.parse('''
class DFlashModel:
    def __init__(self, hparams, block_count, model_tensors):
        self.hparams = hparams
        self.block_count = block_count
        self.model_tensors = {name: None for name in model_tensors}
class Gemma4DSparkModel(DFlashModel):
    pass
''')
stub.body[1].body = [init]
scope = {}
exec(compile(ast.fix_missing_locations(stub), str(source), 'exec'), scope)

def execute(case):
    try:
        model = scope['Gemma4DSparkModel'](
            case['hparams'], case['block_count'], case['model_tensor_names'])
        return {'state': {'dflash_config': model.dflash_config,
                          'rope_parameters': model.rope_parameters}}
    except Exception as error:
        return {'error': f'{type(error).__name__}: {error}'}

def valid_case(label, rng):
    count = rng.randrange(1, 10)
    hp = {'attention_k_eq_v': True,
          'layer_types': ['full_attention'] * count,
          'hidden_activation': 'gelu_pytorch_tanh',
          'vocab_size': rng.choice([128, 256, 32000]),
          'dflash_config': {},
          'rope_parameters': {'full_attention': {'rope_type': rng.choice(['default', 'proportional'])}}}
    return {'label': label, 'hparams': hp, 'block_count': count,
            'model_tensor_names': ['model.lm_head.weight']}

cases = []
rng = random.Random(0xB13726)
base = valid_case('valid-default', rng)
cases.append(base)
for field, value in [
    ('attention_k_eq_v', False),
    ('layer_types', ['sliding_attention']),
    ('hidden_activation', 'silu'),
    ('attention_bias', True),
    ('enable_moe_block', True),
    ('draft_vocab_size', 1),
    ('rope_parameters', {'full_attention': {'rope_type': 'linear'}}),
    ('markov_head_type', 'stateful'),
]:
    case = valid_case(f'reject-{field}', rng)
    case['hparams'][field] = value
    cases.append(case)
missing_head = valid_case('missing-lm-head', rng)
missing_head['model_tensor_names'] = []
cases.append(missing_head)
cases.append(valid_case('empty-rope-defaults', rng))
cases[-1]['hparams']['rope_parameters'] = {}
cases.append(valid_case('config-markov-vanilla-overrides-hparam', rng))
cases[-1]['hparams']['markov_head_type'] = 'other'
cases[-1]['hparams']['dflash_config']['markov_head_type'] = 'vanilla'
truthy_integer = valid_case('truthy-attention-k-eq-v', rng)
truthy_integer['hparams']['attention_k_eq_v'] = 1
cases.append(truthy_integer)
missing_vocab = valid_case('missing-vocab-size', rng)
del missing_vocab['hparams']['vocab_size']
cases.append(missing_vocab)
for label, field_value in [('null-dflash-config', None), ('list-dflash-config', [0]),
                           ('string-dflash-config', 'bad')]:
    case = valid_case(label, rng)
    case['hparams']['dflash_config'] = field_value
    cases.append(case)
for label, field_value in [('string-rope', 'bad'), ('list-rope', [0]),
                           ('null-full-rope', {'full_attention': None})]:
    case = valid_case(label, rng)
    case['hparams']['rope_parameters'] = field_value
    cases.append(case)

for seed in range(64):
    rng = random.Random(0xD5A4C + seed)
    for index in range(16):
        case = valid_case(f'random-{seed}-{index}', rng)
        hp = case['hparams']
        if rng.random() < .4:
            hp['attention_k_eq_v'] = rng.choice([False, None, 0, 'yes'])
        if rng.random() < .4:
            hp['layer_types'] = [rng.choice(['full_attention', 'sliding_attention'])
                                 for _ in range(case['block_count'])]
        if rng.random() < .35:
            hp['hidden_activation'] = rng.choice(['gelu_pytorch_tanh', 'silu', 'gelu'])
        if rng.random() < .35:
            hp['attention_bias'] = rng.choice([True, False])
        if rng.random() < .35:
            hp['enable_moe_block'] = rng.choice([True, False])
        if rng.random() < .35:
            hp['draft_vocab_size'] = rng.choice([None, hp['vocab_size'], 1, hp['vocab_size'] + 1])
        if rng.random() < .35:
            hp['markov_head_type'] = rng.choice(['vanilla', 'other'])
        if rng.random() < .35:
            hp['dflash_config']['markov_head_type'] = rng.choice(['vanilla', 'other'])
        if rng.random() < .4:
            hp['rope_parameters'] = rng.choice([
                {}, {'rope_type': 'default'}, {'rope_type': 'proportional'},
                {'full_attention': {'rope_type': 'linear'}},
                {'full_attention': {'rope_type': 'default'}},
            ])
        if rng.random() < .2:
            case['model_tensor_names'] = []
        cases.append(case)

for case in cases:
    case['expected'] = execute(case)
Path(sys.argv[1]).write_text(json.dumps(cases), encoding='utf-8')
print(f'generated {len(cases)} Gemma4 DSpark init cases from b13726')
