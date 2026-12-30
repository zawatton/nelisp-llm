#!/usr/bin/env python3
"""Execute the FP8 layout action branch from b13726 ModelBase."""
import ast
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/base.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
klass = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ModelBase')
prepare = next(n for n in klass.body if isinstance(n, ast.FunctionDef) and n.name == '_prepare_fp8_e4m3_tensors')
branch = next(n for n in ast.walk(prepare) if isinstance(n, ast.If)
              and isinstance(n.test, ast.BoolOp) and any(isinstance(x, ast.Name) and x.id == 'unsupported_layout' for x in n.test.values))
channel = next(n.value for n in ast.walk(prepare) if isinstance(n, ast.Assign)
               and any(isinstance(t, ast.Name) and t.id == 'is_channel_scale' for t in n.targets))
class Rewrite(ast.NodeTransformer):
    def visit_Attribute(self, node):
        if isinstance(node.value, ast.Name) and node.value.id in ('scale', 'weight'):
            if node.attr == 'shape': return ast.copy_location(ast.Name(node.value.id + '_shape', ast.Load()), node)
            if node.attr == 'ndim': return ast.copy_location(ast.Call(ast.Name('len', ast.Load()), [ast.Name(node.value.id + '_shape', ast.Load())], []), node)
        return self.generic_visit(node)
    def visit_Call(self, node):
        if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id == 'self' and node.func.attr == '_is_nvfp4_compressed_tensors':
            return ast.copy_location(ast.Name('compressed_tensors', ast.Load()), node)
        return self.generic_visit(node)
    def visit_Continue(self, node):
        return ast.copy_location(ast.Return(ast.Constant('skip')), node)
branch = Rewrite().visit(branch)
channel = Rewrite().visit(channel)
method = ast.FunctionDef(name='run', args=ast.arguments(posonlyargs=[], args=[
    ast.arg(arg='weight_name'), ast.arg(arg='scale_name'), ast.arg(arg='weight_shape'),
    ast.arg(arg='scale_shape'), ast.arg(arg='unsupported_layout'), ast.arg(arg='quant_method'),
    ast.arg(arg='compressed_tensors')], kwonlyargs=[], kw_defaults=[], defaults=[]), body=[
        ast.Assign([ast.Name('scale_size', ast.Store())], ast.Call(ast.Name('prod', ast.Load()), [ast.Name('scale_shape', ast.Load())], [])),
        ast.Assign([ast.Name('is_channel_scale', ast.Store())], channel),
        ast.Assign([ast.Name('quant_config', ast.Store())], ast.Dict([ast.Constant('quant_method')], [ast.Name('quant_method', ast.Load())])), branch,
        ast.Return(ast.Constant('accept'))], decorator_list=[])
ns = {'prod': __import__('math').prod}
exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])), str(source), 'exec'), ns)

def decide(c):
    try:
        return ns['run'](c['weight_name'], c['scale_name'], c['weight'], c['scale'],
                         c['unsupported'], c['method'], c['compressed'])
    except ValueError as error:
        return str(error)

cases = []
def add(name, weight, scale, unsupported=False, method=None, compressed=False, wname='layers.0.attn.q_proj.weight', sname='layers.0.attn.q_proj.weight_scale'):
    c = {'name':name, 'weight_name':wname, 'scale_name':sname, 'weight':weight, 'scale':scale,
         'unsupported':unsupported, 'method':method, 'compressed':compressed}
    c['expected'] = decide(c)
    cases.append(c)
add('per-tensor', [8,16], [1])
add('per-channel', [8,16], [8])
add('unsupported-shape-error', [8,16], [8,2])
add('explicit-layout-error', [8,16], [1], unsupported=True)
add('modelopt-scale-inv-skip', [8,16], [8,2], method='modelopt', sname='x.weight_scale_inv')
add('modelopt-mixed-scale-inv-skip', [8,16], [8,2], method='modelopt_mixed', sname='x.weight_scale_inv')
add('modelopt-other-scale-error', [8,16], [8,2], method='modelopt', sname='x.weight_scale')
add('compressed-skip', [8,16], [8,2], compressed=True)
add('compressed-precedes-error', [8,16], [1], unsupported=True, compressed=True)
add('python-repr-name', [4,4], [2,2], wname="layer's.weight", sname='scale')
rng = random.Random(716392)
for seed in range(512):
    wrank = rng.randrange(0, 5); srank = rng.randrange(0, 6)
    weight = [rng.randrange(0, 33) for _ in range(wrank)]
    scale = [rng.randrange(0, 33) for _ in range(srank)]
    if seed % 3 == 0 and weight and scale: scale[0] = weight[0]
    if seed % 5 == 0 and len(scale) > 1: scale[1:] = [1] * (len(scale) - 1)
    method = rng.choice([None, 'modelopt', 'modelopt_mixed', 'compressed-tensors', 'other'])
    add(f'seed-{seed}', weight, scale, bool(rng.randrange(4) == 0), method,
        bool(rng.randrange(5) == 0), sname='x.weight_scale_inv' if rng.randrange(2) else 'x.weight_scale')
Path(sys.argv[1]).write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} FP8 layout action cases from b13726')
