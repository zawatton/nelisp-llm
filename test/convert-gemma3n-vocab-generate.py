#!/usr/bin/env python3
"""Execute b13726 Gemma3NModel.set_vocab on controlled model stubs.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/gemma.py')
tree = ast.parse(source.read_text(encoding='utf-8'))
classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
def method(class_name):
    return next(n for n in classes[class_name].body
                if isinstance(n, ast.FunctionDef) and n.name == 'set_vocab')
parent = method('Gemma3Model')
child = method('Gemma3NModel')
for fn in (parent, child):
    fn.decorator_list = []
    for arg in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs):
        arg.annotation = None
    fn.returns = None

stubs = ast.parse('''
class FakePath:
    def __init__(self, present): self.present = present
    def __truediv__(self, name): return self
    def is_file(self): return self.present
class FakeWriter:
    def __init__(self, model): self.model = model
    def add_add_space_prefix(self, value): self.model.calls.append(["space", value])
class Gemma3Model:
    def _set_vocab_sentencepiece(self):
        self.calls.append(["sentencepiece", "vocab_size_per_layer_input" in self.hparams,
                           self.hparams.get("vocab_size_per_layer_input")])
    def _set_vocab_gpt2(self):
        self.calls.append(["gpt2", "vocab_size_per_layer_input" in self.hparams,
                           self.hparams.get("vocab_size_per_layer_input")])
class Gemma3NModel(Gemma3Model):
    pass
''')
stubs.body[-1].body = [child]
stubs.body[-2].body.append(parent)
scope = {}
exec(compile(ast.fix_missing_locations(stubs), str(source), 'exec'), scope)

values = [None, 0, 1, 262144, -1, False, True, 'layer-vocab']
cases = []
for has_key in (False, True):
    for value in ([None] if not has_key else values):
        for tokenizer_present in (False, True):
            cases.append((has_key, value, tokenizer_present))
for seed in range(64):
    rng = random.Random(0xB13726 + seed)
    for _ in range(16):
        cases.append((rng.choice((False, True)), rng.choice(values),
                      rng.choice((False, True))))

out = []
for has_key, value, tokenizer_present in cases:
    hparams = {'vocab_size': 262400}
    if has_key:
        hparams['vocab_size_per_layer_input'] = value
    model = scope['Gemma3NModel']()
    model.hparams = hparams
    model.dir_model = scope['FakePath'](tokenizer_present)
    model.calls = []
    model.gguf_writer = scope['FakeWriter'](model)
    model.set_vocab()
    out.append({'hparams': {'vocab_size': 262400,
                            **({'vocab_size_per_layer_input': value} if has_key else {})},
                'has_key': has_key, 'value': value,
                'tokenizer_present': tokenizer_present, 'calls': model.calls})
Path(sys.argv[1]).write_text(json.dumps(out), encoding='utf-8')
print(f'generated {len(out)} Gemma3n set_vocab cases from b13726 source')
