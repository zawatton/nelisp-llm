#!/usr/bin/env python3
"""Execute b13726 JaisModel.set_vocab and write its source-derived case.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/jais.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
jais = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'JaisModel')
method = next(n for n in jais.body if isinstance(n, ast.FunctionDef) and n.name == 'set_vocab')
method.decorator_list = []
for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    arg.annotation = None
method.returns = None
class_node = ast.ClassDef(name='JaisModel', bases=[ast.Name(id='object', ctx=ast.Load())],
                          keywords=[], body=[method], decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[class_node], type_ignores=[])),
             str(source), 'exec'), scope)

model = scope['JaisModel']()
model.calls = []
model._set_vocab_gpt2 = lambda: model.calls.append(['set_vocab_gpt2'])
model.set_vocab()
case = {'label': 'gpt2-vocabulary-delegation',
        'expected': {'operations': model.calls}}
out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps([case], separators=(',', ':')), encoding='utf-8')
print('generated 1 Jais vocab case from b13726 source')
