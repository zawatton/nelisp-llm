#!/usr/bin/env python3
"""Execute b13726 GemmaModel.set_vocab with recording dependencies.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/gemma.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
gemma = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'GemmaModel')
method = next(n for n in gemma.body if isinstance(n, ast.FunctionDef) and n.name == 'set_vocab')
method.decorator_list = []
for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    arg.annotation = None
method.returns = None
class_node = ast.ClassDef(name='GemmaModel', bases=[ast.Name(id='object', ctx=ast.Load())],
                          keywords=[], body=[method], decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[class_node], type_ignores=[])),
             str(source), 'exec'), scope)

class SpecialVocab:
    def __init__(self, directory, load_merges, special_token_types):
        self.directory = directory
        self.calls = [['special_vocab_init', load_merges, special_token_types]]
        self._chat_template = 'default'
        GGUF.last = self
    @property
    def chat_template(self): return self._chat_template
    @chat_template.setter
    def chat_template(self, value):
        self._chat_template = value
        self.calls.append(['special_vocab_chat_template', value])
    def _set_special_token(self, name, token_id):
        self.calls.append(['special_token', name, token_id])
    def add_to_gguf(self, _writer): self.calls.append(['special_vocab_add_to_gguf'])

class GGUF:
    SpecialVocab = SpecialVocab
    last = None

class Writer:
    def __init__(self): self.calls = []
    def add_add_space_prefix(self, value): self.calls.append(['add_add_space_prefix', value])

def execute():
    model = scope['GemmaModel']()
    model.dir_model = '/model'
    model.gguf_writer = Writer()
    model.calls = []
    model._set_vocab_sentencepiece = lambda: model.calls.append(['set_vocab_sentencepiece'])
    scope['gguf'] = GGUF
    model.set_vocab()
    return {'operations': model.calls + GGUF.last.calls + model.gguf_writer.calls}

case = {'label': 'gemma-special-token-vocabulary', 'expected': execute()}
out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps([case], separators=(',', ':')), encoding='utf-8')
print('generated 1 Gemma vocab case from b13726 source')
