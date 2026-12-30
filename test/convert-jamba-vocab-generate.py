#!/usr/bin/env python3
"""Execute b13726 JambaModel.set_vocab for parity cases.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/jamba.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
jamba = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'JambaModel')
method = next(n for n in jamba.body if isinstance(n, ast.FunctionDef) and n.name == 'set_vocab')
method.decorator_list = []
for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    arg.annotation = None
method.returns = None
class_node = ast.ClassDef(name='JambaModel', bases=[ast.Name(id='object', ctx=ast.Load())],
                          keywords=[], body=[method], decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[class_node], type_ignores=[])),
             str(source), 'exec'), scope)

class PathPart:
    def __init__(self, present): self.present = present
    def is_file(self): return self.present
class ModelDir:
    def __init__(self, present): self.present = present
    def __truediv__(self, name):
        assert name == 'tokenizer.model'
        return PathPart(self.present)
class Writer:
    def __init__(self): self.calls = []
    def add_add_space_prefix(self, value): self.calls.append(['add_add_space_prefix', value])

def execute(present):
    model = scope['JambaModel']()
    model.dir_model = ModelDir(present)
    model.gguf_writer = Writer()
    model._set_vocab_sentencepiece = lambda: model.gguf_writer.calls.append(['set_vocab_sentencepiece'])
    model._set_vocab_llama_hf = lambda: model.gguf_writer.calls.append(['set_vocab_llama_hf'])
    model.set_vocab()
    return {'operations': model.gguf_writer.calls}

cases = []
def add(label, present):
    cases.append({'label': label, 'tokenizer_model_present': present,
                  'expected': execute(present)})

add('sentencepiece-file', True)
add('llama-hf-fallback', False)
rng = random.Random(0xB13726)
for seed in range(32):
    rng.seed(0xB13726 + seed)
    for index in range(40):
        add(f'random-{seed}-{index}', rng.choice([True, False]))

out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} Jamba vocab cases from b13726 source')
