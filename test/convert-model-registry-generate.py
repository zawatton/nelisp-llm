#!/usr/bin/env python3
"""Reference harness for llama.cpp b13726 model registration methods.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.
"""
import ast
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

source = Path('/tmp/llama-ref/src/conversion/base.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
base = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ModelBase')

def extract(name):
    fn = next(n for n in base.body if isinstance(n, ast.FunctionDef) and n.name == name)
    fn.decorator_list = []
    for arg in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs):
        arg.annotation = None
    fn.returns = None
    return fn

class Kind:
    def __init__(self, name): self.name = name

class ModelType:
    TEXT = Kind('TEXT')
    MMPROJ = Kind('MMPROJ')

class ModelBase:
    _model_classes = {ModelType.TEXT: {}, ModelType.MMPROJ: {}}

log_lines = []
class Logger:
    def error(self, message): log_lines.append(message)

scope = {'gguf': SimpleNamespace(MODEL_ARCH=SimpleNamespace(MMPROJ='MMPROJ')),
         'ModelType': ModelType, 'ModelBase': ModelBase, 'AnyModel': object,
         'logger': Logger()}
methods = [extract(name) for name in ('register', 'from_model_architecture',
                                      'print_registered_models')]
exec(compile(ast.fix_missing_locations(ast.Module(body=methods, type_ignores=[])),
              str(source), 'exec'), scope)
reference_register = scope['register']
reference_lookup = scope['from_model_architecture']
reference_print = scope['print_registered_models']
ModelBase.register = reference_register
ModelBase.from_model_architecture = reference_lookup
ModelBase.print_registered_models = reference_print


def execute(case):
    ModelBase._model_classes = {ModelType.TEXT: {}, ModelType.MMPROJ: {}}
    classes = {}
    for item in case['registrations']:
        cls = type(item['class'], (), {'model_arch': item['model_arch']})
        classes[item['class']] = cls
        try:
            reference_register(ModelBase, *item['names'])(cls)
        except Exception as error:
            return {'error': f'{type(error).__name__}: {error}'}
    registry = {kind.name: {name: cls.__name__ for name, cls in entries.items()}
                for kind, entries in ModelBase._model_classes.items()}
    log_lines.clear()
    reference_print(ModelBase)
    printed = list(log_lines)
    results = []
    for query in case['queries']:
        model_type = getattr(ModelType, query['type'])
        try:
            result = reference_lookup(ModelBase, query['arch'], model_type)
            results.append({'class': result.__name__})
        except Exception as error:
            results.append({'error': f'{type(error).__name__}: {error}'})
    return {'registry': registry, 'queries': results, 'log_lines': printed}

cases = []
def add(label, registrations, queries):
    case = {'name': label, 'registrations': registrations, 'queries': queries}
    case['expected'] = execute(case)
    cases.append(case)

add('text-and-mmproj-routing', [
    {'class': 'TextLlama', 'model_arch': 'LLAMA', 'names': ['LlamaForCausalLM', 'LlamaModel']},
    {'class': 'VisionLlava', 'model_arch': 'MMPROJ', 'names': ['LlavaForConditionalGeneration']},
], [{'arch': 'LlamaForCausalLM', 'type': 'TEXT'},
    {'arch': 'LlavaForConditionalGeneration', 'type': 'MMPROJ'},
    {'arch': 'LlavaForConditionalGeneration', 'type': 'TEXT'},
    {'arch': 'missing', 'type': 'MMPROJ'}])
add('duplicate-names-overwrite', [
    {'class': 'First', 'model_arch': 'LLAMA', 'names': ['duplicate', 'left']},
    {'class': 'Second', 'model_arch': 'QWEN2', 'names': ['duplicate', 'right']},
], [{'arch': 'duplicate', 'type': 'TEXT'}, {'arch': 'left', 'type': 'TEXT'},
    {'arch': 'right', 'type': 'TEXT'}])
add('empty-registry-lookups', [], [{'arch': 'missing', 'type': 'TEXT'},
    {'arch': 'missing', 'type': 'MMPROJ'},
    {'arch': "Arch'Quote", 'type': 'TEXT'}])
add('empty-register-assertion', [
    {'class': 'Empty', 'model_arch': 'LLAMA', 'names': []},
], [])

for seed in (611923, 907633, 246751, 379337, 886171, 520567, 104759, 772757):
    rng = random.Random(seed)
    for index in range(96):
        registrations = []
        for class_index in range(rng.randrange(0, 8)):
            registrations.append({
                'class': f'C{seed}_{index}_{class_index}',
                'model_arch': rng.choice(['LLAMA', 'QWEN2', 'BERT', 'MMPROJ']),
                'names': [rng.choice(['A', 'B', 'C', 'D', 'MMPROJName'])
                          for _ in range(rng.randrange(1, 5))],
            })
        queries = [{'arch': rng.choice(['A', 'B', 'C', 'D', 'MMPROJName', 'missing']),
                    'type': rng.choice(['TEXT', 'MMPROJ'])}
                   for _ in range(rng.randrange(1, 10))]
        add(f'seed-{seed}-{index}', registrations, queries)

Path(sys.argv[1]).write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} ModelBase registration cases from b13726')
