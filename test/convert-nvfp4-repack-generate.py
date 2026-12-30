#!/usr/bin/env python3
"""Execute b13726 ModelBase._repack_nvfp4 through tiny NumPy tensors."""
import ast
import json
import random
import sys
from pathlib import Path
import numpy as np

source = Path('/tmp/llama-ref/src/conversion/base.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
klass = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ModelBase')
def get_method(name):
    node = next(n for n in klass.body if isinstance(n, ast.FunctionDef) and n.name == name)
    node.returns = None
    for arg in [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]: arg.annotation = None
    if node.args.vararg: node.args.vararg.annotation = None
    if node.args.kwarg: node.args.kwarg.annotation = None
    return node
methods = [get_method(n) for n in ('_nvfp4_pack', '_scale_is_trivial', '_write_scale_tensor', '_repack_nvfp4')]
class Tensor:
    def __init__(self, data, dtype=None): self.data = np.asarray(data, dtype=dtype)
    @property
    def shape(self): return self.data.shape
    def contiguous(self): return self
    def view(self, dtype): return Tensor(self.data.view(dtype))
    def reshape(self, *shape): return Tensor(self.data.reshape(*shape))
    def to(self, dtype): return Tensor(self.data.astype(dtype))
    def numpy(self): return self.data
    def float(self): return Tensor(self.data.astype(np.float32))
    def sum(self): return self.data.sum()
    def numel(self): return self.data.size
    def __and__(self, other): return Tensor(self.data & other)
    def __or__(self, other): return Tensor(self.data | (other.data if isinstance(other, Tensor) else other))
    def __rshift__(self, other): return Tensor(self.data >> other)
    def __lshift__(self, other): return Tensor(self.data << other)
    def __getitem__(self, key): return Tensor(self.data[key])
class Torch:
    uint8 = np.uint8
    @staticmethod
    def stack(tensors, dim=-1): return Tensor(np.stack([t.data for t in tensors], axis=dim))
class Writer:
    def __init__(self): self.events=[]
    def add_tensor(self, name, data, raw_dtype=None):
        values = data.tolist() if hasattr(data, 'tolist') else list(data)
        self.events.append(['add_tensor', name, values] + ([raw_dtype] if raw_dtype else []))
class Logger:
    def info(self, *args): pass
class GGUF:
    class GGMLQuantizationType: NVFP4='NVFP4'
module = ast.Module(body=[ast.ClassDef(name='Reference', bases=[], keywords=[], body=methods, decorator_list=[])], type_ignores=[])
scope={'np':np, 'torch':Torch, 'gguf':GGUF, 'logger':Logger()}
exec(compile(ast.fix_missing_locations(module), str(source), 'exec'), scope)
Reference=scope['Reference']
def map_name(self, name): return self.mapping[name]
def tag(self, name, new_name): self.writer.events.append(['tag_prec_a4', name, new_name])
Reference.map_tensor_name=map_name
Reference._tag_prec_a4=tag

def run(name, mapped, weight, scale, scale2, input_scale):
    model=Reference(); model.mapping={name:mapped}; model.writer=Writer(); model.gguf_writer=model.writer
    model._repack_nvfp4(name, Tensor(weight, np.uint8), Tensor(scale, np.uint8),
                        Tensor(scale2, np.float32), Tensor(input_scale, np.float32))
    return model.writer.events
cases=[]
def add(label, name, mapped, rows, blocks, seed, s2, ins):
    rng=random.Random(seed)
    weight=[[rng.randrange(256) for _ in range(blocks*8)] for _ in range(rows)]
    scale=[[rng.randrange(256) for _ in range(blocks)] for _ in range(rows)]
    cases.append({'name':label,'tensor_name':name,'mapped_name':mapped,'weight':weight,
                  'scale':scale,'scale2':s2,'input_scale':ins,
                  'expected':run(name,mapped,weight,scale,s2,ins)})
add('scalar-input-scale-omitted','model.layers.0.mlp.up_proj.weight','blk.0.ffn_up.weight',1,4,1,[0.5],[1.0])
add('vector-input-scale-written','model.layers.2.mlp.down_proj.weight','blk.2.ffn_down.weight',2,8,2,[0.25,0.5],[0.5,0.75])
add('near-one-input-scale-omitted','model.layers.1.attn_q.weight','blk.1.attn_q.weight',1,4,3,[2.0],[1.0000005])
add('outside-tolerance-input-scale-written','model.layers.3.attn_k.weight','blk.3.attn_k.weight',1,4,4,[1.25],[1.000002])
rng=random.Random(716398)
for seed in range(128):
    rows=rng.randrange(1,4); blocks=rng.choice([4,8,12]); idx=rng.randrange(6)
    name=f'model.layers.{idx}.mlp.{rng.choice(["up_proj","down_proj","gate_proj"])}.weight'
    mapped=f'blk.{idx}.ffn_{rng.choice(["up","down","gate"])}.weight'
    scale2=[rng.choice([0.25,0.5,1.5,2.0])]
    input_scale=[rng.choice([0.25,0.5,1.0,1.0000005,1.000002])]
    add(f'seed-{seed}',name,mapped,rows,blocks,seed+100,scale2,input_scale)
Path(sys.argv[1]).write_text(json.dumps(cases,separators=(',',':')),encoding='utf-8')
print(f'generated {len(cases)} NVFP4 repack states from b13726')
