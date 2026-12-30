#!/usr/bin/env python3
"""Execute b13726 Gemma4Model.set_vocab with tokenizer row fixtures.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/gemma.py')
tree = ast.parse(source.read_text(encoding='utf-8'))
model_class = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                   and n.name == 'Gemma4Model')
method = next(n for n in model_class.body if isinstance(n, ast.FunctionDef)
              and n.name == 'set_vocab')
method.decorator_list = []
for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    arg.annotation = None
method.returns = None
node = ast.ClassDef(name='Gemma4Model', bases=[], keywords=[], body=[method], decorator_list=[])

class Vocab:
    def __init__(self, directory):
        self.rows = directory.rows
        self.vocab_size = directory.vocab_size
    def all_tokens(self): return iter(self.rows)

class SpecialVocab:
    def __init__(self, directory, load_merges=False):
        self.directory, self.load_merges = directory, load_merges
    def add_to_gguf(self, writer):
        for row in self.directory.special_operations:
            getattr(writer, row[0])(*row[1:])

class GGUF:
    LlamaHfVocab = Vocab
    SpecialVocab = SpecialVocab
    TokenType = type('TokenType', (), {'USER_DEFINED': 4})

class Writer:
    def __init__(self): self.calls = []
    def __getattr__(self, name):
        def add(*args):
            def convert(value):
                if isinstance(value, bytes): return value.decode('utf-8')
                if isinstance(value, list): return [convert(x) for x in value]
                return value
            self.calls.append([name, *[convert(x) for x in args]])
        return add

scope = {'gguf': GGUF, 'logger': type('Logger', (), {'info': staticmethod(lambda *_: None)})}
exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])),
             str(source), 'exec'), scope)

def execute(case):
    model = scope['Gemma4Model']()
    model.dir_model = type('Directory', (), {
        'rows': [(row[0].encode('utf-8'), row[1], row[2]) for row in case['rows']],
        'vocab_size': case['vocab_size'],
        'special_operations': case.get('special_operations', [])})()
    model.gguf_writer = Writer()
    try:
        model.set_vocab()
    except Exception as error:
        return {'error': f'{type(error).__name__}: {error}', 'calls': model.gguf_writer.calls}
    return {'calls': model.gguf_writer.calls}

visible = ['<|channel>', '<channel|>', '<|tool_call>', '<tool_call|>',
           '<|tool_response>', '<tool_response|>', '<|"|>']
cases = []
cases.append({'label': 'visible-token-types', 'rows': [[token, 0.0, 1] for token in visible],
              'vocab_size': len(visible)})
cases.append({'label': 'ordinary-token-types', 'rows': [['plain', -2.0, 3], ['<|channel>', 1.0, 0]],
              'vocab_size': 2})
cases.append({'label': 'vocab-size-mismatch', 'rows': [['plain', 0.0, 1]], 'vocab_size': 2})
for seed in range(64):
    rng = random.Random(0xB13726 + seed)
    for index in range(16):
        rows = []
        for row_index in range(rng.randrange(1, 20)):
            token = rng.choice(visible + [f'token_{seed}_{index}_{row_index}',
                                          f'<|ordinary_{row_index}|>'])
            rows.append([token, rng.choice([-1.0, 0.0, .25, 1.0]), rng.randrange(0, 7)])
        cases.append({'label': f'random-{seed}-{index}', 'rows': rows,
                      'vocab_size': len(rows)})
for case in cases: case['expected'] = execute(case)
Path(sys.argv[1]).write_text(json.dumps(cases), encoding='utf-8')
print(f'generated {len(cases)} Gemma4 vocab cases from b13726 source')
