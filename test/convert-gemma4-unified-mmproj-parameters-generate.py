#!/usr/bin/env python3
"""Execute b13726 Gemma4UnifiedVisionAudioModel metadata override.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/gemma.py')
tree = ast.parse(source.read_text(encoding='utf-8'))
klass = next(node for node in tree.body
             if isinstance(node, ast.ClassDef) and node.name == 'Gemma4UnifiedVisionAudioModel')
method = next(node for node in klass.body
              if isinstance(node, ast.FunctionDef) and node.name == 'set_gguf_parameters')
for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    arg.annotation = None
method.returns = None
stub = ast.parse('''
class Gemma4VisionAudioModel:
    def set_gguf_parameters(self):
        pass
class Gemma4UnifiedVisionAudioModel(Gemma4VisionAudioModel):
    pass
''')
stub.body[1].body = [method]

class Projector:
    GEMMA4UV = 'gemma4uv'
    GEMMA4UA = 'gemma4ua'
class GGUF: VisionProjectorType = Projector
class Writer:
    def __init__(self): self.calls = []
    def __getattr__(self, name):
        def add(*args): self.calls.append([name, *args])
        return add

scope = {'gguf': GGUF}
exec(compile(ast.fix_missing_locations(stub), str(source), 'exec'), scope)
model = scope['Gemma4UnifiedVisionAudioModel']()
model.gguf_writer = Writer()
model.set_gguf_parameters()
cases = [{'label': 'projector-override', 'expected': model.gguf_writer.calls}]
Path(sys.argv[1]).write_text(json.dumps(cases), encoding='utf-8')
print(f'generated {len(cases)} Gemma4 Unified mmproj parameter cases from b13726')
