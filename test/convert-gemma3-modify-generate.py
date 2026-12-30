#!/usr/bin/env python3
"""Execute b13726 Gemma3 tensor modifications, including tokenizer row counts.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import io
import json
import random
import sys
from pathlib import Path

import gguf

conversion = Path('/tmp/llama-ref/src/conversion')
base_tree = ast.parse((conversion / 'base.py').read_text(encoding='utf-8'))
gemma_tree = ast.parse((conversion / 'gemma.py').read_text(encoding='utf-8'))
base = next(n for n in base_tree.body if isinstance(n, ast.ClassDef) and n.name == 'ModelBase')
gemma3 = next(n for n in gemma_tree.body if isinstance(n, ast.ClassDef)
              and n.name == 'Gemma3Model')
base_methods = [next(n for n in base.body if isinstance(n, ast.FunctionDef)
                     and n.name == name) for name in ('modify_tensors', 'map_tensor_name')]
gemma_methods = [next(n for n in gemma3.body if isinstance(n, ast.FunctionDef)
                      and n.name == name) for name in ('norm_shift', 'modify_tensors')]
for method in (*base_methods, *gemma_methods):
    for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
        arg.annotation = None
    method.returns = None

class Tensor:
    def __init__(self, data): self.data = data
    def __getitem__(self, key): return Tensor(self.data[key])
    def __add__(self, offset): return Tensor(shift(self.data, offset))

def shift(data, offset):
    return [shift(value, offset) for value in data] if isinstance(data, list) else data + offset
def plain(value): return value.data if isinstance(value, Tensor) else value

class ModelDir:
    def __init__(self, present): self.present = present
    def __truediv__(self, name): return ModelFile(name, self.present)

class ModelFile:
    def __init__(self, name, present): self.name, self.present = name, present
    def is_file(self): return self.present

class Logger:
    @staticmethod
    def debug(_message): pass

base_node = ast.ClassDef(name='ModelBase', bases=[], keywords=[], body=base_methods,
                         decorator_list=[])
text_node = ast.ClassDef(name='TextModel', bases=[ast.Name(id='ModelBase', ctx=ast.Load())],
                         keywords=[], body=[ast.Pass()], decorator_list=[])
gemma_node = ast.ClassDef(name='Gemma3Model', bases=[ast.Name(id='TextModel', ctx=ast.Load())],
                          keywords=[], body=gemma_methods, decorator_list=[])
scope = {'gguf': gguf, 'logger': Logger, 'json': json}
def source_open(path, *_args, **_kwargs):
    assert path.name == 'tokenizer.json'
    return io.StringIO(json.dumps(scope['active_tokenizer']))
scope['open'] = source_open
exec(compile(ast.fix_missing_locations(ast.Module(body=[base_node, text_node, gemma_node],
                                                  type_ignores=[])),
             str(conversion / 'gemma.py'), 'exec'), scope)

def execute(case):
    model = object.__new__(scope['Gemma3Model'])
    model.dir_model = ModelDir(case['tokenizer_model_present'])
    model.tensor_map = gguf.get_tensor_name_map(gguf.MODEL_ARCH.GEMMA3, 4)
    model.fuse_gate_up_exps = False
    model.fuse_qkv = False
    model._create_vocab_sentencepiece = lambda: (case['sentencepiece_tokens'], None)
    scope['active_tokenizer'] = case['tokenizer_json']
    try:
        outputs = [(name, plain(data)) for name, data in
                   model.modify_tensors(Tensor(case['data']), case['name'], case['bid'])]
    except Exception as exc:
        return {'error': f'{type(exc).__name__}: {exc}'}
    return {'outputs': outputs}

cases = []
def add(label, present, name, data, spm_tokens, vocab, added, bid=None):
    case = {'label': label, 'tokenizer_model_present': present, 'name': name,
            'data': data, 'sentencepiece_tokens': [f't{i}' for i in range(spm_tokens)],
            'tokenizer_json': {'model': {'vocab': {f't{i}': i for i in range(vocab)}},
                               'added_tokens': [{'id': vocab + i} for i in range(added)]},
            'bid': bid}
    case['vocab_size'] = spm_tokens if present else vocab + added
    case['expected'] = execute(case); cases.append(case)

add('sentencepiece-truncation', True, 'model.embed_tokens.weight',
    [[i, i + 1] for i in range(8)], 5, 3, 2)
add('json-vocab-truncation', False, 'model.embed_tokens.weight',
    [[i, i + 1] for i in range(8)], 4, 3, 2)
add('norm-shift', True, 'model.layers.0.input_layernorm.weight', [0, 1, -1], 4, 3, 1, 0)
add('ordinary-projection', False, 'model.layers.0.self_attn.q_proj.weight',
    [[1, 2], [3, 4]], 4, 3, 1, 0)
add('name-with-embed-token-substring', False, 'wrapper.embed_tokens.weight.extra',
    [[1], [2], [3]], 4, 2, 1)

rng = random.Random(0xB13726)
names = ['model.embed_tokens.weight', 'model.layers.{bid}.input_layernorm.weight',
         'model.layers.{bid}.post_attention_layernorm.weight',
         'model.layers.{bid}.self_attn.q_proj.weight',
         'model.layers.{bid}.mlp.up_proj.weight']
for seed in range(32):
    rng.seed(0xB13726 + seed)
    for index in range(40):
        present = rng.choice([True, False])
        spm_count, vocab_count, added_count = rng.randrange(1, 9), rng.randrange(1, 9), rng.randrange(0, 4)
        bid = rng.randrange(4)
        name = rng.choice(names).format(bid=bid)
        rows, cols = rng.randrange(1, 11), rng.randrange(1, 5)
        data = [[rng.randrange(-5, 6) for _ in range(cols)] for _ in range(rows)]
        add(f'random-{seed}-{index}', present, name, data,
            spm_count, vocab_count, added_count, None if 'embed_tokens' in name else bid)

out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} Gemma3 modify cases from b13726 source')
