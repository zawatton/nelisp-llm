#!/usr/bin/env python3
"""Execute b13726 _flush_nvfp4_experts with tiny NumPy data."""
import ast
import json
import random
import sys
from pathlib import Path
import numpy as np
import gguf

source=Path('/tmp/llama-ref/src/conversion/base.py')
tree=ast.parse(source.read_text(encoding='utf-8'),filename=str(source))
klass=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='ModelBase')
def get_method(name):
    node=next(n for n in klass.body if isinstance(n,ast.FunctionDef) and n.name==name)
    node.returns=None
    for arg in [*node.args.posonlyargs,*node.args.args,*node.args.kwonlyargs]: arg.annotation=None
    return node
flush=get_method('_flush_nvfp4_experts')
write_scales=get_method('_write_scales_tensor')
class Writer:
    def __init__(self): self.events=[]
    def add_tensor(self,name,data,raw_dtype=None):
        self.events.append(['add_tensor',name,data.tolist(),raw_dtype.name if hasattr(raw_dtype,'name') else raw_dtype])
class Logger:
    def info(self,*args): pass
reference=ast.ClassDef(name='Reference',bases=[],keywords=[],body=[flush,write_scales],decorator_list=[])
scope={'np':np,'gguf':gguf,'logger':Logger()}
exec(compile(ast.fix_missing_locations(ast.Module(body=[reference],type_ignores=[])),str(source),'exec'),scope)
Reference=scope['Reference']
def map_name(self,name): return self.mapping[name]
def tag(self,name,new_name): self.writer.events.append(['tag_prec_a4',name,new_name])
Reference.map_tensor_name=map_name
Reference._tag_prec_a4=tag

def run(case):
    model=Reference(); model.writer=Writer(); model.gguf_writer=model.writer
    model.mapping={f"model.layers.{case['bid']}.mlp.experts.{case['projection']}.weight":case['mapped']}
    key=(case['bid'],case['projection'])
    expert_blocks={key:[(eid,np.asarray(data,dtype=np.uint8)) for eid,data in case['blocks']]}
    expert_scales={key:case['scales'][:]}; input_scales={key:case['input_scales'][:]}
    shapes={key:case['shape'][:]}; names={key:case['source_name']}
    model._flush_nvfp4_experts(key,expert_blocks,expert_scales,input_scales,shapes,names,case['bid'],case['projection'])
    return model.writer.events, [len(expert_blocks),len(expert_scales),len(input_scales),len(shapes),len(names)]

cases=[]
def add(label,bid,projection,mapped,rows,cols,experts,seed,scale_vals,input_vals):
    rng=random.Random(seed)
    blocks=[(eid,[[rng.randrange(256) for _ in range(cols)] for _ in range(rows)]) for eid in range(experts)]
    rng.shuffle(blocks)
    scales=[(eid,scale_vals[eid%len(scale_vals)]) for eid in range(experts)]; rng.shuffle(scales)
    inputs=[(eid,input_vals[eid%len(input_vals)]) for eid in range(experts)]; rng.shuffle(inputs)
    c={'name':label,'bid':bid,'projection':projection,'mapped':mapped,'shape':[rows,cols],
       'source_name':f'model.layers.{bid}.mlp.experts.0.{projection}.weight',
       'blocks':blocks,'scales':scales,'input_scales':inputs}
    c['expected'],c['remaining']=run(c); cases.append(c)
add('one-expert',0,'gate_proj','blk.0.ffn_gate_exps.weight',1,36,1,1,[0.5],[0.75])
add('sorted-three-experts',2,'up_proj','blk.2.ffn_up_exps.weight',2,72,3,2,[0.25,0.5,2.0],[0.5,1.0,0.75])
add('all-inputs-near-one',1,'down_proj','blk.1.ffn_down_exps.weight',1,36,4,3,[1.25],[1.0,1.0000005])
add('mixed-projection-and-layer',4,'gate_proj','mapped.expert_gate.weight',3,108,5,4,[0.125,0.25,0.5],[0.25,2.0,1.0])
rng=random.Random(716399)
for seed in range(128):
    bid=rng.randrange(0,32); proj=rng.choice(['gate_proj','up_proj','down_proj']); count=rng.randrange(1,7)
    rows=rng.randrange(1,4); cols=rng.choice([36,72,108])
    scales=[rng.choice([0.25,0.5,1.5,2.0]) for _ in range(rng.randrange(1,4))]
    inputs=[rng.choice([0.25,0.5,1.0,1.0000005,1.000002]) for _ in range(rng.randrange(1,4))]
    add(f'seed-{seed}',bid,proj,f'blk.{bid}.expert.{proj}.weight',rows,cols,count,seed+100,scales,inputs)
Path(sys.argv[1]).write_text(json.dumps(cases,separators=(',',':')),encoding='utf-8')
print(f'generated {len(cases)} NVFP4 expert flush cases from b13726')
