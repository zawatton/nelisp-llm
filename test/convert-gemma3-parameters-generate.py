#!/usr/bin/env python3
"""Execute b13726 TextModel and Gemma3Model parameter setters.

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
base = next(n for n in base_tree.body if isinstance(n, ast.ClassDef) and n.name == 'ModelBase')
text = next(n for n in base_tree.body if isinstance(n, ast.ClassDef) and n.name == 'TextModel')
gemma3 = next(n for n in gemma_tree.body if isinstance(n, ast.ClassDef)
              and n.name == 'Gemma3Model')
find_hparam = next(n for n in base.body if isinstance(n, ast.FunctionDef)
                   and n.name == 'find_hparam')
parent = next(n for n in text.body if isinstance(n, ast.FunctionDef)
              and n.name == 'set_gguf_parameters')
method = next(n for n in gemma3.body if isinstance(n, ast.FunctionDef)
              and n.name == 'set_gguf_parameters')
for node in (find_hparam, parent, method):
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

base_node = ast.ClassDef(name='ModelBase', bases=[], keywords=[],
                         body=[find_hparam], decorator_list=[])
text_node = ast.ClassDef(name='TextModel', bases=[ast.Name(id='ModelBase', ctx=ast.Load())],
                         keywords=[], body=[parent], decorator_list=[])
gemma_node = ast.ClassDef(name='Gemma3Model', bases=[ast.Name(id='TextModel', ctx=ast.Load())],
                          keywords=[], body=[method], decorator_list=[])
scope = {'gguf': gguf, 'logger': Logger}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base_node, text_node, gemma_node],
                                                  type_ignores=[])),
             str(conversion / 'gemma.py'), 'exec'), scope)

def execute(case):
    model = scope['Gemma3Model']()
    model.hparams = case['hparams']
    model.rope_parameters = case['rope_parameters']
    model.block_count = case['block_count']
    model.ftype = case['file_type']
    model.gguf_writer = Writer()
    try:
        model.set_gguf_parameters()
    except Exception as error:
        return {'error': f'{type(error).__name__}: {error}'}
    return {'calls': model.gguf_writer.calls}

cases = []
def add(label, hparams=None, rope=None, blocks=4, file_type=gguf.LlamaFileType.MOSTLY_F16):
    case = {'label': label, 'hparams': hparams or {}, 'rope_parameters': rope or {},
            'block_count': blocks, 'file_type': int(file_type)}
    case['expected'] = execute({**case, 'file_type': file_type})
    cases.append(case)

add('empty-defaults')
add('all-explicit', {'max_position_embeddings': 2048, 'num_attention_heads': 16,
                     'rms_norm_eps': 1e-6, 'head_dim': 128,
                     'final_logit_softcapping': 30.0, 'sliding_window_pattern': 2,
                     'sliding_window': 512, 'num_key_value_heads': 4},
    {'rope_theta': 10000})
add('full-attention-rope', {'sliding_window_pattern': 1},
    {'full_attention': {'rope_theta': 10000}})
add('default-window-key-error', {})
add('removed-softcap-null', {'attn_logit_softcapping': None})
add('removed-softcap-zero-is-invalid', {'attn_logit_softcapping': 0})
add('final-softcap-zero', {'attn_logit_softcapping': None,
                           'final_logit_softcapping': 0,
                           'sliding_window_pattern': 1})
add('window-pattern-one-bool', {'sliding_window_pattern': True})
add('window-pattern-zero', {'sliding_window_pattern': 0,
                            'sliding_window': 256})
add('rope-null-value', {'sliding_window_pattern': 1}, {'rope_theta': None})

keys = ['max_position_embeddings', 'num_attention_heads', 'rms_norm_eps', 'head_dim',
        'final_logit_softcapping', 'sliding_window_pattern', 'sliding_window',
        'num_key_value_heads', 'attn_logit_softcapping', 'hidden_size',
        'intermediate_size', 'num_hidden_layers', 'n_head', 'max_position_embeddings']
values = [None, 0, 1, 2, 4, 128, 512, 0.0001, 30.0, False, True]
for seed in range(96):
    rng = random.Random(0xB13726 + seed)
    for index in range(20):
        hparams = {}
        for _ in range(rng.randrange(0, 9)):
            hparams[rng.choice(keys)] = rng.choice(values)
        rope = {}
        if rng.random() < .75:
            rope[rng.choice(['rope_theta', 'ignored'])] = rng.choice(values)
        if rng.random() < .45:
            rope['full_attention'] = {'rope_theta': rng.choice(values)}
        add(f'random-{seed}-{index}', hparams, rope, rng.randrange(1, 33))

Path(sys.argv[1]).write_text(json.dumps(cases, ensure_ascii=True), encoding='utf-8')
print(f'generated {len(cases)} Gemma3 parameter cases from b13726 source')
