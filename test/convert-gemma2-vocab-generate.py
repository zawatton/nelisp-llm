#!/usr/bin/env python3
"""Execute b13726 Gemma2Model.set_vocab with a recording writer.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/gemma.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
gemma2 = next(n for n in tree.body if isinstance(n, ast.ClassDef)
              and n.name == 'Gemma2Model')
method = next(n for n in gemma2.body if isinstance(n, ast.FunctionDef)
              and n.name == 'set_vocab')
method.decorator_list = []
for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    arg.annotation = None
method.returns = None
node = ast.ClassDef(name='Gemma2Model', bases=[ast.Name(id='object', ctx=ast.Load())],
                    keywords=[], body=[method], decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])),
             str(source), 'exec'), scope)

class Writer:
    def __init__(self): self.calls = []
    def add_add_space_prefix(self, value): self.calls.append(['add_add_space_prefix', value])

model = scope['Gemma2Model']()
model.gguf_writer = Writer()
model.calls = []
model._set_vocab_sentencepiece = lambda: model.calls.append(['set_vocab_sentencepiece'])
model.set_vocab()
case = {'label': 'sentencepiece-no-add-space-prefix',
        'expected': {'operations': model.calls + model.gguf_writer.calls}}
out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps([case], separators=(',', ':')), encoding='utf-8')
print('generated 1 Gemma2 vocab case from b13726 source')
