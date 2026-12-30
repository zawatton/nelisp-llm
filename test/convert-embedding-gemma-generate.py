#!/usr/bin/env python3
"""Execute b13726 EmbeddingGemma parameter setup on input matrices.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml Authors.
"""
import ast
import io
import json
import random
import sys
from pathlib import Path

import gguf

conversion = Path('/tmp/llama-ref/src/conversion')
base_tree = ast.parse((conversion / 'base.py').read_text(encoding='utf-8'))
gemma_tree = ast.parse((conversion / 'gemma.py').read_text(encoding='utf-8'))
base = next(n for n in base_tree.body if isinstance(n, ast.ClassDef) and n.name == 'ModelBase')
text = next(n for n in base_tree.body if isinstance(n, ast.ClassDef) and n.name == 'TextModel')
gemma3 = next(n for n in gemma_tree.body if isinstance(n, ast.ClassDef)
              and n.name == 'Gemma3Model')
embedding = next(n for n in gemma_tree.body if isinstance(n, ast.ClassDef)
                 and n.name == 'EmbeddingGemma')
find_hparam = next(n for n in base.body if isinstance(n, ast.FunctionDef)
                   and n.name == 'find_hparam')
try_pooling = next(n for n in text.body if isinstance(n, ast.FunctionDef)
                   and n.name == '_try_set_pooling_type')
parent = next(n for n in text.body if isinstance(n, ast.FunctionDef)
              and n.name == 'set_gguf_parameters')
gemma_set = next(n for n in gemma3.body if isinstance(n, ast.FunctionDef)
                 and n.name == 'set_gguf_parameters')
embedding_set = next(n for n in embedding.body if isinstance(n, ast.FunctionDef)
                     and n.name == 'set_gguf_parameters')
for node in (find_hparam, try_pooling, parent, gemma_set, embedding_set):
    node.decorator_list = []
    for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
        arg.annotation = None
    node.returns = None

class Writer:
    def __init__(self): self.calls = []
    def __getattr__(self, name):
        def add(*args): self.calls.append([name, *args])
        return add

class Logger:
    @staticmethod
    def info(*_args): pass

class ModelPath:
    def __init__(self, path): self.path = path
    def __truediv__(self, child): return ModelPath(f'{self.path}/{child}')
    def is_file(self): return self.path in scope['files']
    def __str__(self): return self.path

base_node = ast.ClassDef(name='ModelBase', bases=[], keywords=[],
                         body=[find_hparam, try_pooling], decorator_list=[])
text_node = ast.ClassDef(name='TextModel', bases=[ast.Name(id='ModelBase', ctx=ast.Load())],
                         keywords=[], body=[parent, try_pooling], decorator_list=[])
gemma_node = ast.ClassDef(name='Gemma3Model', bases=[ast.Name(id='TextModel', ctx=ast.Load())],
                          keywords=[], body=[gemma_set], decorator_list=[])
embedding_node = ast.ClassDef(name='EmbeddingGemma',
                              bases=[ast.Name(id='Gemma3Model', ctx=ast.Load())],
                              keywords=[], body=[embedding_set], decorator_list=[])
scope = {'gguf': gguf, 'json': json, 'logger': Logger, 'files': {}}
def source_open(path, *_args, **_kwargs):
    return io.StringIO(json.dumps(scope['files'][path.path]))
scope['open'] = source_open
exec(compile(ast.fix_missing_locations(ast.Module(
    body=[base_node, text_node, gemma_node, embedding_node], type_ignores=[])),
    str(conversion / 'gemma.py'), 'exec'), scope)

def execute(case):
    model = scope['EmbeddingGemma']()
    model.hparams = case['hparams']
    model.rope_parameters = case['rope_parameters']
    model.block_count = case['block_count']
    model.ftype = gguf.LlamaFileType(case['file_type'])
    model.gguf_writer = Writer()
    model.dir_model = ModelPath('/model')
    model.sentence_transformers_dense_modules = case['dense_enabled']
    model.dense_features_dims = {
        prefix: (input_size, output_size)
        for prefix, input_size, output_size in case['dense_dimensions']}
    files = {}
    if case['config_present']:
        files['/model/config.json'] = case['original_config']
    if case['modules'] is not None:
        files['/model/modules.json'] = case['modules']
    for path, config in case['pooling_configs'].items():
        files[f'/model/{path}/config.json'] = config
    if case['embedding_config'] is not None:
        files['/model/embedding_config.json'] = case['embedding_config']
    scope['files'] = files
    try:
        model.set_gguf_parameters()
    except Exception as error:
        return {'error': str(error)}
    return {'calls': model.gguf_writer.calls}

cases = []
def add(label, *, hparams=None, original=None, config_present=True, dense=False,
        dims=None, modules=None, pool_configs=None, embedding_config=None,
        rope=None, blocks=4):
    case = {'label': label, 'hparams': hparams or {'sliding_window': 256,
                                                    'sliding_window_pattern': 1},
            'rope_parameters': rope or {}, 'block_count': blocks,
            'file_type': int(gguf.LlamaFileType.MOSTLY_F16),
            'config_present': config_present,
            'original_config': original or {'sliding_window': 512},
            'dense_enabled': dense, 'dense_dimensions': dims or [],
            'modules': modules, 'pooling_configs': pool_configs or {},
            'embedding_config': embedding_config}
    case['expected'] = execute(case)
    cases.append(case)

add('plain-original-window')
add('dense-two-modules', dense=True,
    dims=[['dense_2', 768, 512], ['dense_3', 512, 384]])
add('dense-disabled', dense=False, dims=[['dense_2', 3, 5]])
add('root-window-missing', original={})
add('root-window-null', original={'sliding_window': None})
add('configured-window-missing', hparams={'sliding_window_pattern': 1})
add('pool-mean', modules=[{'type': 'Pooling', 'path': 'pool'}],
    pool_configs={'pool': {'pooling_mode_mean_tokens': True}})
add('pool-mode-last', modules=[{'type': 'Pooling', 'path': 'pool'}],
    pool_configs={'pool': {'pooling_mode': 'lasttoken'}})
add('pool-unsupported', modules=[{'type': 'Pooling', 'path': 'pool'}],
    pool_configs={'pool': {'pooling_mode': 'max'}})
add('embedding-last-token', embedding_config={'pooling': 'last_token'})
add('embedding-unsupported', embedding_config={'pooling': 'mean'})
add('classifier-pooling-activation',
    hparams={'sliding_window': 256, 'sliding_window_pattern': 1,
             'classifier_pooling': 'mean', 'classifier_activation': 'gelu'})
add('classifier-pooling-invalid',
    hparams={'sliding_window': 256, 'sliding_window_pattern': 1,
             'classifier_pooling': 'max'})
add('classifier-activation-invalid',
    hparams={'sliding_window': 256, 'sliding_window_pattern': 1,
             'classifier_activation': 'relu'})

for seed in range(96):
    rng = random.Random(0xB13726 + seed)
    for index in range(12):
        hparams = {'sliding_window': rng.choice([128, 256, 512, None]),
                   'sliding_window_pattern': rng.choice([1, 2, 4, None])}
        for key in ('final_logit_softcapping', 'num_attention_heads', 'head_dim',
                    'num_key_value_heads', 'rms_norm_eps', 'classifier_pooling',
                    'classifier_activation'):
            if rng.random() < .2:
                hparams[key] = rng.choice([None, 0, 1, 8, 'cls', 'mean', 'gelu', 'silu'])
        modules = None
        pool_configs = {}
        if rng.random() < .4:
            modules = [{'type': 'Dense', 'path': 'dense'}]
        if rng.random() < .3:
            modules = (modules or []) + [{'type': 'MeanPooling', 'path': 'pool'}]
            pool_configs['pool'] = rng.choice([
                {'pooling_mode_mean_tokens': True}, {'pooling_mode_cls_token': True},
                {'pooling_mode_lasttoken': True}, {'pooling_mode': 'cls'}])
        dense = rng.random() < .5
        dims = []
        if dense:
            dims = [[prefix, rng.randrange(1, 1024), rng.randrange(1, 1024)]
                    for prefix in rng.sample(['dense_2', 'dense_3'], rng.randrange(1, 3))]
        embedding_config = (rng.choice([{'pooling': 'last_token'}, {'pooling': None},
                                        {'pooling': 'mean'}]) if rng.random() < .2 else None)
        add(f'random-{seed}-{index}', hparams=hparams,
            original={'sliding_window': rng.choice([128, 256, 512, None])},
            dense=dense, dims=dims, modules=modules, pool_configs=pool_configs,
            embedding_config=embedding_config)

Path(sys.argv[1]).write_text(json.dumps(cases, ensure_ascii=True), encoding='utf-8')
print(f'generated {len(cases)} EmbeddingGemma parameter cases from b13726 source')
