#!/usr/bin/env python3
"""Port reference harness for llama.cpp b13726 ModelBase.__init__.

Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.
"""
import ast
import json
import random
import sys
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

source = Path('/tmp/llama-ref/src/conversion/base.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
base = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ModelBase')
init = next(n for n in base.body if isinstance(n, ast.FunctionDef) and n.name == '__init__')
for arg in (*init.args.posonlyargs, *init.args.args, *init.args.kwonlyargs):
    arg.annotation = None
init.returns = None

class FakeTensor:
    def __init__(self, rank, dtype):
        self.rank, self.dtype = rank, dtype
    def dim(self): return self.rank

class FakeWriter:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

class ModelBase:
    is_mistral_format = False
    model_arch = 'dummy'
    def __init__(self, *args, **kwargs):
        pass
    @classmethod
    def load_hparams(cls, _directory, _is_mistral):
        return loaded_hparams
    def index_tensors(self, remote_hf_model_id=None):
        return OrderedDict((name, FakeTensor(rank, dtype))
                           for name, rank, dtype in tensor_specs)
    def get_tensors(self):
        return ((name, tensor) for name, tensor in self.model_tensors.items())
    def _include_ple_tensor(self, name, tensor):
        return (name, tensor)

class TextModel(ModelBase): pass
class MmprojModel(ModelBase): pass
class Probe(ModelBase): pass

gguf = SimpleNamespace(
    LlamaFileType=SimpleNamespace(GUESSED='GUESSED', MOSTLY_F16='MOSTLY_F16',
                                  MOSTLY_BF16='MOSTLY_BF16', MOSTLY_F32='MOSTLY_F32'),
    GGUFEndian=SimpleNamespace(BIG='BIG', LITTLE='LITTLE'),
    MODEL_ARCH_NAMES={'dummy': 'dummy-arch'}, GGUFWriter=FakeWriter)
torch = SimpleNamespace(bfloat16='bfloat16', float16='float16')
namespace = {'ModelBase': ModelBase, 'TextModel': TextModel, 'MmprojModel': MmprojModel,
             'gguf': gguf, 'torch': torch,
             'logger': SimpleNamespace(info=lambda *args, **kwargs: None),
             '_mistral_common_installed': False,
             '_mistral_import_error_msg': ('Mistral format requires `mistral-common` to be installed. Please run '
                                      '`pip install mistral-common[image,audio]` to install it.')}
exec(compile(ast.fix_missing_locations(ast.Module(body=[init], type_ignores=[])),
              str(source), 'exec'), namespace)
ModelBase.__init__ = namespace['__init__']

loaded_hparams = {'loaded': True}
tensor_specs = []

def execute(case):
    global loaded_hparams, tensor_specs, _mistral_common_installed
    _mistral_common_installed = case['mistral_common_installed']
    loaded_hparams = case['loaded_hparams']
    tensor_specs = case['tensors']
    cls = Probe if case['concrete'] else ModelBase
    model = cls.__new__(cls)
    model.is_mistral_format = case['is_mistral_format']
    kwargs = dict(case['kwargs'])
    kwargs['hparams'] = case['hparams']
    try:
        model.__init__('model-dir', case['ftype'], 'model.gguf', **kwargs)
    except Exception as error:
        return {'error': str(error)}
    writer = model.gguf_writer.kwargs
    return {'state': {
        'ple_only': model.ple_only, 'no_ple': model.no_ple, '_has_ple': model._has_ple,
        'ftype': model.ftype, 'is_big_endian': model.is_big_endian, 'use_temp_file': model.use_temp_file,
        'endianess': model.endianess, 'use_temp_file': model.use_temp_file,
        'lazy': model.lazy, 'dry_run': model.dry_run,
        'remote_hf_model_id': model.remote_hf_model_id,
        'sentence_transformers_dense_modules': model.sentence_transformers_dense_modules,
        'target_model_dir': model.target_model_dir,
        'fuse_gate_up_exps': model.fuse_gate_up_exps, 'fuse_qkv': model.fuse_qkv,
        '_gate_exp_buffer': model._gate_exp_buffer, '_up_exp_buffer': model._up_exp_buffer,
        '_unfusable_gate_up_layers': sorted(model._unfusable_gate_up_layers),
        '_q_buffer': model._q_buffer, '_k_buffer': model._k_buffer, '_v_buffer': model._v_buffer,
        '_q_bias_buffer': model._q_bias_buffer, '_k_bias_buffer': model._k_bias_buffer,
        '_v_bias_buffer': model._v_bias_buffer,
        '_fusable_qkv_weight_layers': sorted(model._fusable_qkv_weight_layers),
        '_fusable_qkv_bias_layers': sorted(model._fusable_qkv_bias_layers),
        'hparams': model.hparams, 'model_tensors': list(model.model_tensors),
        'metadata_override': model.metadata_override, 'model_name': model.model_name,
        'dir_model_card': model.dir_model_card, '_is_nvfp4': model._is_nvfp4,
        '_is_mxfp4': model._is_mxfp4, '_nvfp4_global_algo': model._nvfp4_global_algo,
        '_nvfp4_layer_algo': model._nvfp4_layer_algo, '_prec_a4': model._prec_a4,
        '_fp8_as_q8': model._fp8_as_q8, '_preserve_fp8': model._preserve_fp8,
        '_fp8_dequantized': sorted(model._fp8_dequantized),
        '_fp8_e4m3_preserved': sorted(model._fp8_e4m3_preserved),
        'disable_mistral_community_chat_template': model.disable_mistral_community_chat_template,
    }, 'writer': {
        'path': writer['path'], 'arch': writer['arch'], 'endianess': writer['endianess'],
        'use_temp_file': writer['use_temp_file'], 'split_max_tensors': writer['split_max_tensors'],
        'split_max_size': writer['split_max_size'], 'dry_run': writer['dry_run'],
        'small_first_shard': writer['small_first_shard'],
        'ple_filter': writer['tensor_filter'] is not None,
    }}

cases = []
def add(label, tensors=None, **overrides):
    kwargs = {
        'is_big_endian': False, 'use_temp_file': False, 'eager': False,
        'metadata_override': None, 'model_name': None,
        'split_max_tensors': 0, 'split_max_size': 0, 'dry_run': False,
        'small_first_shard': False, 'remote_hf_model_id': None,
        'disable_mistral_community_chat_template': False,
        'sentence_transformers_dense_modules': False, 'target_model_dir': None,
        'fuse_gate_up_exps': False, 'fp8_as_q8': False, 'fuse_qkv': False,
        'ple_only': False, 'no_ple': False,
    }
    options = {'concrete': True, 'is_mistral_format': False, 'mistral_common_installed': True,
               'ftype': 'GUESSED', 'hparams': {'h': 1}, 'loaded_hparams': {'loaded': True},
               'tensors': tensors or [], 'kwargs': kwargs}
    for key, value in overrides.items():
        if key in kwargs:
            kwargs[key] = value
        else:
            options[key] = value
    options['expected'] = execute(options)
    options['name'] = label
    cases.append(options)

add('empty-guessed-defaults')
add('skip-rank-one-then-f16', tensors=[['vector', 1, 'float16'], ['matrix', 2, 'float16']])
add('detect-bfloat16', tensors=[['first', 3, 'bfloat16'], ['later', 2, 'float16']])
add('unknown-rank-two-continues', tensors=[['first', 2, 'float32'], ['later', 2, 'float16']])
add('known-ftype-does-not-guess', ftype='MOSTLY_F32', tensors=[['m', 2, 'bfloat16']])
add('remote-forces-lazy-even-eager', eager=True, remote_hf_model_id='hf/model')
add('eager-local-is-not-lazy', eager=True)
add('ple-filter', ple_only=True)
add('no-ple-filter', no_ple=True)
add('conflicting-ple-flags', ple_only=True, no_ple=True)
add('mistral-import-error', is_mistral_format=True, mistral_common_installed=False)
add('base-class-not-instantiable', concrete=False)
add('big-endian-writer', is_big_endian=True)
add('all-writer-options', use_temp_file=True, split_max_tensors=17, split_max_size=4096,
    dry_run=True, small_first_shard=True, model_name='tiny', metadata_override='meta.json',
    target_model_dir='target', sentence_transformers_dense_modules=True,
    fuse_gate_up_exps=True, fuse_qkv=True, fp8_as_q8=True)

for seed in (716521, 920447, 114367, 338719, 610781):
    rng = random.Random(seed)
    for index in range(128):
        specs = [[f'tensor.{tensor_id}', rng.randrange(0, 5),
                  rng.choice(['bfloat16', 'float16', 'float32', 'int8'])]
                 for tensor_id in range(rng.randrange(0, 9))]
        add(f'seed-{seed}-{index}', tensors=specs,
            ftype=rng.choice(['GUESSED', 'MOSTLY_F16', 'MOSTLY_F32']),
            eager=bool(rng.randrange(2)),
            remote_hf_model_id=(None if rng.randrange(3) else 'hf/model'),
            is_big_endian=bool(rng.randrange(2)), use_temp_file=bool(rng.randrange(2)),
            split_max_tensors=rng.choice([0, 1, 8]), split_max_size=rng.choice([0, 1024, 2**20]),
            dry_run=bool(rng.randrange(2)), small_first_shard=bool(rng.randrange(2)),
            ple_only=bool(rng.randrange(4) == 0), no_ple=bool(rng.randrange(4) == 0),
            fp8_as_q8=bool(rng.randrange(2)))

Path(sys.argv[1]).write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} ModelBase constructor cases by executing b13726')
