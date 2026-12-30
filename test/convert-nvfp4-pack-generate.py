#!/usr/bin/env python3
"""Execute b13726 _nvfp4_pack using a tiny NumPy-backed Tensor shim."""
import ast
import json
import random
import sys
from pathlib import Path
import numpy as np

source = Path('/tmp/llama-ref/src/conversion/base.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
klass = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ModelBase')
method = next(n for n in klass.body if isinstance(n, ast.FunctionDef) and n.name == '_nvfp4_pack')
method.returns = None
for arg in [*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs]: arg.annotation = None
method.decorator_list = []
class Tensor:
    def __init__(self, data): self.data = np.asarray(data, dtype=np.uint8)
    @property
    def shape(self): return self.data.shape
    def contiguous(self): return self
    def view(self, dtype): return Tensor(self.data.view(dtype))
    def reshape(self, *shape): return Tensor(self.data.reshape(*shape))
    def to(self, dtype): return Tensor(self.data.astype(dtype))
    def numpy(self): return self.data
    def __and__(self, other): return Tensor(self.data & other)
    def __or__(self, other): return Tensor(self.data | (other.data if isinstance(other, Tensor) else other))
    def __rshift__(self, other): return Tensor(self.data >> other)
    def __lshift__(self, other): return Tensor(self.data << other)
    def __getitem__(self, key): return Tensor(self.data[key])
class Torch:
    uint8 = np.uint8
    @staticmethod
    def stack(tensors, dim=-1): return Tensor(np.stack([t.data for t in tensors], axis=dim))
ref = ast.ClassDef(name='Reference', bases=[], keywords=[], body=[method], decorator_list=[])
scope = {'np': np, 'torch': Torch}
exec(compile(ast.fix_missing_locations(ast.Module(body=[ref], type_ignores=[])), str(source), 'exec'), scope)

def oracle(weight, scale):
    raw, shape = scope['Reference']._nvfp4_pack(Tensor(weight), Tensor(scale))
    return [raw.tolist(), shape]

cases=[]
def add(name, rows, blocks, seed):
    rng=random.Random(seed)
    weight=[[rng.randrange(256) for _ in range(blocks*8)] for _ in range(rows)]
    scale=[[rng.randrange(256) for _ in range(blocks)] for _ in range(rows)]
    cases.append({'name':name,'weight':weight,'scale':scale,'expected':oracle(weight,scale)})
add('single-superblock-one-row',1,4,1)
add('two-superblocks-one-row',1,8,2)
add('three-rows-three-superblocks',3,12,3)
add('zero-weight-codes',2,4,4)
cases[-1]['weight']=[[0]*32 for _ in range(2)]
cases[-1]['scale']=[[0x80,0xff,0x01,0x7f] for _ in range(2)]
cases[-1]['expected']=oracle(cases[-1]['weight'],cases[-1]['scale'])
cases.append({'name':'nibble-boundaries','weight':[[0x0f,0xf0,0x11,0x22,0x33,0x44,0x55,0x66]*4],
              'scale':[[0x80,0xff,0x7f,0x00]],'expected':None})
cases[-1]['expected']=oracle(cases[-1]['weight'],cases[-1]['scale'])
rng=random.Random(716397)
for seed in range(128):
    rows=rng.randrange(1,5); blocks=rng.choice([4,8,12,16])
    add(f'seed-{seed}',rows,blocks,seed+50)
Path(sys.argv[1]).write_text(json.dumps(cases,separators=(',',':')),encoding='utf-8')
print(f'generated {len(cases)} NVFP4 pack cases from b13726')
