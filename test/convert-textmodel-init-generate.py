#!/usr/bin/env python3
"""Run the exact llama.cpp b13726 TextModel.__init__ for parity cases.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.
"""
import ast
import copy
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

source = Path('/tmp/llama-ref/src/conversion/base.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
def method(class_name, method_name):
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == method_name)
    fn.decorator_list = []
    for arg in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs):
        arg.annotation = None
    fn.returns = None
    return fn

def function(function_name):
    return next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == function_name)

class ModelType:
    TEXT = 'TEXT'
    MMPROJ = 'MMPROJ'

class ModelBase:
    def __init__(self, *args, **kwargs): pass

class TextModel(ModelBase):
    model_type = ModelType.TEXT

map_calls = []
def get_tensor_name_map(architecture, blocks):
    map_calls.append([architecture, blocks])
    return (architecture, blocks)

gguf = SimpleNamespace(get_tensor_name_map=get_tensor_name_map)
namespace = {'ModelType': ModelType, 'gguf': gguf, 'ModelBase': ModelBase}
find_hparam_ast = method('ModelBase', 'find_hparam')
text_init_ast = method('TextModel', '__init__')
architecture_ast = function('get_model_architecture')
architecture_ast.returns = None
for arg in (*architecture_ast.args.posonlyargs, *architecture_ast.args.args,
            *architecture_ast.args.kwonlyargs):
    arg.annotation = None
exec(compile(ast.fix_missing_locations(ast.Module(
    body=[find_hparam_ast, architecture_ast], type_ignores=[])),
    str(source), 'exec'), namespace)
ModelBase.find_hparam = namespace['find_hparam']
text_class_ast = ast.ClassDef(name='TextModel', bases=[ast.Name(id='ModelBase', ctx=ast.Load())],
                              keywords=[], body=[text_init_ast], decorator_list=[])
exec(compile(ast.fix_missing_locations(ast.Module(body=[text_class_ast], type_ignores=[])),
              str(source), 'exec'), namespace)
TextModel = namespace['TextModel']
get_model_architecture = namespace['get_model_architecture']

def execute(case):
    model = TextModel.__new__(TextModel)
    model.hparams = copy.deepcopy(case['hparams'])
    model.is_mistral_format = case['mistral']
    model.model_arch = case['model_arch']
    model.model_type = ModelType.TEXT
    map_calls.clear()
    try:
        model.__init__()
    except Exception as error:
        return {'error': str(error)}
    return {'hf_arch': model.hf_arch, 'hparams': model.hparams,
            'block_count': model.block_count, 'rope_parameters': model.rope_parameters,
            'tensor_map_args': map_calls[-1]}

cases = []
def add(label, hparams, model_arch='LLAMA', mistral=False):
    item = {'name': label, 'hparams': hparams, 'model_arch': model_arch, 'mistral': mistral}
    item['expected'] = execute(item)
    cases.append(item)

add('standard-config', {'architectures': ['LlamaForCausalLM'], 'num_hidden_layers': 4,
                        'hidden_size': 8, 'rope_theta': 10000})
add('text-config-overrides-root', {'architectures': ['Outer'], 'num_hidden_layers': 2,
                                    'text_config': {'architectures': ['Inner'],
                                                    'num_hidden_layers': 5,
                                                    'rope_scaling': {'type': 'linear'}}})
add('architecture-special-case', {'architectures': ['StepVLForConditionalGeneration'],
                                   'text_config': {'architectures': ['Different'],
                                                   'num_hidden_layers': 3}})
add('mistral-skip-architecture-detection', {'num_hidden_layers': 3, 'rope_theta': 10000},
    model_arch='MISTRAL', mistral=True)

for seed in (621433, 275921, 710987, 461119, 137899, 993149):
    rng = random.Random(seed)
    for number in range(120):
        hparams = {'architectures': [rng.choice(['LlamaForCausalLM', 'Qwen2ForCausalLM',
                                                  'Outer', 'StepVLForConditionalGeneration'])],
                   rng.choice(['n_layers', 'num_hidden_layers', 'n_layer', 'num_layers']): rng.randrange(1, 33),
                   'hidden_size': rng.choice([8, 16, 32, 64])}
        if rng.randrange(2):
            hparams['text_config'] = {'architectures': [rng.choice(['Inner', 'Qwen2ForCausalLM'])],
                                      rng.choice(['n_layers', 'num_hidden_layers']): rng.randrange(1, 24)}
        if rng.randrange(2):
            hparams[rng.choice(['rope_parameters', 'rope_scaling'])] = rng.choice([
                {'rope_theta': 10000.0}, {'type': 'linear', 'factor': 2.0}, {}, None])
        for key in ('rope_theta', 'local_rope_theta', 'partial_rotary_factor',
                    'original_max_position_embeddings'):
            if rng.randrange(4) == 0:
                hparams[key] = rng.choice([10000.0, 1.0, 0.5, 4096])
        add(f'seed-{seed}-{number}', hparams, model_arch=rng.choice(['LLAMA', 'QWEN2', 'MISTRAL']))

Path(sys.argv[1]).write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} TextModel constructor cases from b13726')
