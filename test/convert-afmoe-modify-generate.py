#!/usr/bin/env python3
"""Execute b13726 AfmoeModel.modify_tensors with tiny CPU tensors."""
import ast
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/afmoe.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
klass = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'AfmoeModel')
method = next(n for n in klass.body if isinstance(n, ast.FunctionDef) and n.name == 'modify_tensors')
method.returns = None
for arg in [*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs]: arg.annotation = None
if method.args.vararg: method.args.vararg.annotation = None
if method.args.kwarg: method.args.kwarg.annotation = None
base = ast.ClassDef(name='ModelBase', bases=[], keywords=[], body=[
    ast.FunctionDef(name='modify_tensors', args=ast.arguments(posonlyargs=[], args=[ast.arg(arg='self'), ast.arg(arg='data_torch'), ast.arg(arg='name'), ast.arg(arg='bid')], kwonlyargs=[], kw_defaults=[], defaults=[]),
                    body=[ast.Return(ast.List([ast.Tuple([ast.Name('name', ast.Load()), ast.Name('data_torch', ast.Load())], ast.Load())], ast.Load()))], decorator_list=[]),
    ast.FunctionDef(name='find_hparam', args=ast.arguments(posonlyargs=[], args=[ast.arg(arg='self'), ast.arg(arg='keys')], kwonlyargs=[], kw_defaults=[], defaults=[]),
                    body=[ast.For(ast.Name('key', ast.Store()), ast.Name('keys', ast.Load()),
                                  [ast.If(ast.Compare(ast.Name('key', ast.Load()), [ast.In()], [ast.Attribute(ast.Name('self', ast.Load()), 'hparams', ast.Load())]),
                                           [ast.Return(ast.Subscript(ast.Attribute(ast.Name('self', ast.Load()), 'hparams', ast.Load()), ast.Name('key', ast.Load()), ast.Load()))], [])], []),
                          ast.Raise(ast.Call(ast.Name('KeyError', ast.Load()), [ast.Constant('num_experts')], []), None)], decorator_list=[])
], decorator_list=[])
refclass = ast.ClassDef(name='ReferenceAfmoe', bases=[ast.Name('ModelBase', ast.Load())], keywords=[], body=[method], decorator_list=[])
class TinyTensor:
    def __init__(self, data): self.data = data
    def tolist(self): return self.data
class TinyTorch:
    @staticmethod
    def stack(tensors, dim=0):
        if dim != 0: raise ValueError('only stack dim=0 is used by AfmoeModel')
        return TinyTensor([tensor.data for tensor in tensors])
scope = {'torch': TinyTorch}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base, refclass], type_ignores=[])), str(source), 'exec'), scope)

cases = []
def run_case(label, expert_count, block_count, inputs):
    model = scope['ReferenceAfmoe']()
    model.hparams = {'num_local_experts': expert_count}
    model.block_count = block_count
    model._experts = None
    outputs = []
    for item in inputs:
        data = TinyTensor(item['data'])
        outputs.extend(model.modify_tensors(data, item['name'], item['bid']))
    cases.append({'name':label, 'experts':expert_count, 'blocks':block_count,
                  'inputs':inputs,
                  'outputs':[[name, data.tolist()] for name, data in outputs]})

def layer_inputs(bid, experts, shape, base_value, order=None):
    projections = ['gate_proj', 'up_proj', 'down_proj']
    items = [(eid, projection) for eid in range(experts) for projection in projections]
    if order is not None: items = [items[i] for i in order]
    out = []
    size = 1
    for d in shape: size *= d
    for ordinal, (eid, projection) in enumerate(items):
        values = [base_value + ordinal * size + i for i in range(size)]
        data = values
        for dim in reversed(shape[1:]):
            data = [data[i:i+dim] for i in range(0, len(data), dim)]
        if len(shape) > 1:
            # The first dimension's rows are already represented by the reshape above.
            pass
        out.append({'name':f'model.layers.{bid}.mlp.experts.{eid}.{projection}.weight',
                    'bid':bid, 'data':data})
    return out

run_case('non-expert-delegated', 2, 1, [{'name':'model.layers.0.self_attn.q_proj.weight', 'bid':0, 'data':[[1,2],[3,4]]}])
run_case('incomplete-one-entry', 1, 1, layer_inputs(0, 1, [2], 0)[:1])
run_case('one-expert-complete', 1, 1, layer_inputs(0, 1, [2], 10))
run_case('two-experts-shuffled', 2, 1, layer_inputs(0, 2, [2,2], 20, [5,0,3,2,1,4]))
run_case('two-blocks-interleaved', 2, 2, layer_inputs(0,2,[2],100)+layer_inputs(1,2,[2],200))
rng = random.Random(716395)
for seed in range(128):
    n = rng.randrange(1, 4); blocks = rng.randrange(1, 4)
    shape = [rng.randrange(1, 4) for _ in range(rng.randrange(1, 4))]
    items = []
    for bid in range(blocks):
        layer = layer_inputs(bid, n, shape, seed * 1000 + bid * 100)
        rng.shuffle(layer)
        keep = rng.randrange(len(layer) + 1)
        items.extend(layer[:keep])
    rng.shuffle(items)
    run_case(f'seed-{seed}', n, blocks, items)
Path(sys.argv[1]).write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} Afmoe expert-buffer cases from b13726')
