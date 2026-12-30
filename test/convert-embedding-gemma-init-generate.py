#!/usr/bin/env python3
"""Execute b13726 EmbeddingGemma.__init__ dense discovery.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import io
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/gemma.py')
tree = ast.parse(source.read_text(encoding='utf-8'))
embedding = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                 and n.name == 'EmbeddingGemma')
method = next(n for n in embedding.body if isinstance(n, ast.FunctionDef)
              and n.name == '__init__')
prefix = next(n for n in embedding.body if isinstance(n, ast.FunctionDef)
              and n.name == '_get_dense_prefix')
for node in (method, prefix):
    node.decorator_list = [] if node is method else node.decorator_list
    for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
        arg.annotation = None
    node.returns = None

class ModelPath:
    def __init__(self, path): self.path = path
    def __truediv__(self, child): return ModelPath(f'{self.path}/{child}')
    def is_file(self): return self.path in scope['files']
    def __str__(self): return self.path

base_init_node = ast.parse('''
def __init__(self, *args, **kwargs):
    self.dir_model = kwargs['dir_model']
    self.sentence_transformers_dense_modules = kwargs['sentence_transformers_dense_modules']
''').body[0]
base_node = ast.ClassDef(name='TextModel', bases=[], keywords=[],
                         body=[base_init_node], decorator_list=[])
node = ast.ClassDef(name='EmbeddingGemma', bases=[ast.Name(id='TextModel', ctx=ast.Load())],
                    keywords=[], body=[prefix, method], decorator_list=[])
scope = {'files': {}, 'json': json}
def source_open(path, *_args, **_kwargs):
    return io.StringIO(json.dumps(scope['files'][path.path]))
scope['open'] = source_open
exec(compile(ast.fix_missing_locations(ast.Module(body=[base_node, node], type_ignores=[])),
             str(source), 'exec'), scope)

def execute(case):
    cls = scope['EmbeddingGemma']
    cls.module_paths = []
    cls.dense_features_dims = {}
    files = {}
    if case['modules_present']:
        files['/model/modules.json'] = case['modules']
    for path in case['model_files']:
        files[f'/model/{path}/model.safetensors'] = True
    for path, config in case['module_configs'].items():
        files[f'/model/{path}/config.json'] = config
    scope['files'] = files
    try:
        model = cls(dir_model=ModelPath('/model'),
                    sentence_transformers_dense_modules=case['enabled'])
    except Exception as error:
        return {'error': str(error)}
    return {'module_paths': model.module_paths,
            'dense_dimensions': [[key, *value]
                                 for key, value in model.dense_features_dims.items()]}

cases = []
def add(label, modules=None, *, present=True, enabled=True, model_files=None, configs=None):
    case = {'label': label, 'modules': modules or [], 'modules_present': present,
            'enabled': enabled, 'model_files': model_files or [],
            'module_configs': configs or {}}
    case['expected'] = execute(case)
    cases.append(case)

add('two-dense-modules', [{'type': 'Dense', 'path': '2_Dense'},
                          {'type': 'Projection', 'path': 'other'},
                          {'type': 'Dense', 'path': '3_Dense'}],
    model_files=['2_Dense', '3_Dense'],
    configs={'2_Dense': {'in_features': 768, 'out_features': 512},
             '3_Dense': {'in_features': 512, 'out_features': 384}})
add('disabled', [{'type': 'Dense', 'path': '2_Dense'}], enabled=False,
    model_files=['2_Dense'], configs={'2_Dense': {'in_features': 3, 'out_features': 4}})
add('modules-file-absent', [{'type': 'Dense', 'path': '2_Dense'}], present=False,
    model_files=['2_Dense'])
add('weight-absent', [{'type': 'Dense', 'path': '2_Dense'}])
add('config-absent', [{'type': 'Dense', 'path': '2_Dense'}], model_files=['2_Dense'])
add('config-null-dimension', [{'type': 'Dense', 'path': '2_Dense'}],
    model_files=['2_Dense'], configs={'2_Dense': {'in_features': None, 'out_features': 4}})
add('duplicate-module-path', [{'type': 'Dense', 'path': '2_Dense'},
                              {'type': 'Dense', 'path': '2_Dense'}],
    model_files=['2_Dense'], configs={'2_Dense': {'in_features': 7, 'out_features': 9}})
add('unknown-dense-path', [{'type': 'Dense', 'path': 'other'}],
    model_files=['other'], configs={'other': {'in_features': 5, 'out_features': 6}})
add('missing-type', [{'path': '2_Dense'}])
add('missing-path', [{'type': 'Dense'}])

for seed in range(56):
    rng = random.Random(0xB13726 + seed)
    for index in range(16):
        paths = rng.sample(['2_Dense', '3_Dense', 'other_Dense', 'module'],
                           rng.randrange(0, 4))
        modules = [{'type': rng.choice(['Dense', 'Linear', 'ProjectionDense', 'Pooling']),
                    'path': path} for path in paths]
        model_files = [path for path in paths if rng.random() < .7]
        configs = {}
        for path in model_files:
            if rng.random() < .7:
                configs[path] = {'in_features': rng.choice([None, 2, 8, 32]),
                                 'out_features': rng.choice([None, 3, 16, 64])}
        add(f'random-{seed}-{index}', modules, present=rng.random() < .9,
            enabled=rng.random() < .75, model_files=model_files, configs=configs)

Path(sys.argv[1]).write_text(json.dumps(cases, ensure_ascii=True), encoding='utf-8')
print(f'generated {len(cases)} EmbeddingGemma init cases from b13726 source')
