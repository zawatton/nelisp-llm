#!/usr/bin/env python3
"""Execute b13726 ModelBase.__init_subclass__ with generated classes.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.
"""
import ast
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/base.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
base = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'TextModel')
method = next(n for n in base.body if isinstance(n, ast.FunctionDef)
              and n.name == '__init_subclass__')
for arg in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    arg.annotation = None
method.returns = None
reference_base = ast.ClassDef(name='ReferenceModelBase', bases=[], keywords=[],
                              body=[ast.Assign(targets=[ast.Name(id='model_arch', ctx=ast.Store())],
                                               value=ast.Constant(value='INHERITED')),
                                    method], decorator_list=[])
namespace = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[reference_base], type_ignores=[])),
              str(source), 'exec'), namespace)
ReferenceModelBase = namespace['ReferenceModelBase']

def execute(case):
    attrs = {}
    if case['own_model_arch']:
        attrs['model_arch'] = case['value']
    try:
        type(case['class_name'], (ReferenceModelBase,), attrs)
        return {'ok': True}
    except Exception as error:
        return {'ok': False, 'error': f'{type(error).__name__}: {error}'}

cases = []
def add(label, class_name, own, value=None):
    case = {'name': label, 'class_name': class_name, 'own_model_arch': own, 'value': value}
    case['expected'] = execute(case)
    cases.append(case)

add('valid-own-model-arch', 'GoodModel', True, 'LLAMA')
add('valid-own-none-model-arch', 'NoneArchModel', True, None)
add('fails-with-inherited-only', 'InheritedModel', False)
add('quoted-class-name', "Model'Quoted", False)
for seed in (529153, 901277, 382883, 720169, 106261, 843301, 268003, 695677):
    rng = random.Random(seed)
    for index in range(100):
        name = rng.choice(['Model', 'Text', 'Vision', 'Audio']) + str(seed) + '_' + str(index)
        add(f'seed-{seed}-{index}', name, rng.choice([False, True]),
            rng.choice(['LLAMA', 'MMPROJ', None]))

Path(sys.argv[1]).write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} ModelBase subclass-validation cases from b13726')
