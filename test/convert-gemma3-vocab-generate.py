#!/usr/bin/env python3
"""Execute b13726 Gemma3 vocab and norm-shift methods.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/gemma.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
gemma3 = next(n for n in tree.body if isinstance(n, ast.ClassDef)
              and n.name == 'Gemma3Model')
methods = [next(n for n in gemma3.body if isinstance(n, ast.FunctionDef)
                and n.name == name) for name in ('set_vocab', 'norm_shift')]
for method in methods:
    method.decorator_list = []
    for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
        arg.annotation = None
    method.returns = None
node = ast.ClassDef(name='Gemma3Model', bases=[ast.Name(id='object', ctx=ast.Load())],
                    keywords=[], body=methods, decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])),
             str(source), 'exec'), scope)

class PathEntry:
    def __init__(self, present): self.present = present
    def is_file(self): return self.present
class ModelDir:
    def __init__(self, present): self.present = present
    def __truediv__(self, _name): return PathEntry(self.present)
class Writer:
    def __init__(self): self.calls = []
    def add_add_space_prefix(self, value): self.calls.append(['add_add_space_prefix', value])

def execute(present, name):
    model = scope['Gemma3Model']()
    model.dir_model = ModelDir(present)
    model.gguf_writer = Writer()
    model._set_vocab_sentencepiece = lambda: model.gguf_writer.calls.append(['set_vocab_sentencepiece'])
    model._set_vocab_gpt2 = lambda: model.gguf_writer.calls.append(['set_vocab_gpt2'])
    model.set_vocab()
    return {'vocab_operations': model.gguf_writer.calls,
            'norm_shift': model.norm_shift(name)}

cases = []
def add(label, present, name):
    cases.append({'label': label, 'tokenizer_model_present': present, 'name': name,
                  'expected': execute(present, name)})

for present in (False, True):
    for name in ('norm.weight', 'model.norm.weight', 'norm.weight.extra',
                 'layer_norm.weight', 'weight', ''):
        add(f'hand-{present}-{name}', present, name)
rng = random.Random(0xB13726)
parts = ['model', 'layers', '0', 'input_layernorm', 'post_attention_layernorm',
         'norm', 'weight', 'bias', 'norm.weight', 'norm.weight.extra', 'encoder', '']
for seed in range(32):
    rng.seed(0xB13726 + seed)
    for index in range(40):
        name = '.'.join(rng.choice(parts) for _ in range(rng.randrange(0, 9)))
        add(f'random-{seed}-{index}', rng.choice([True, False]), name)

out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} Gemma3 vocab/norm cases from b13726 source')
