#!/usr/bin/env python3
"""Execute the channel-scale predicate from b13726 ModelBase."""
import ast
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/base.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
klass = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ModelBase')
prepare = next(n for n in klass.body if isinstance(n, ast.FunctionDef) and n.name == '_prepare_fp8_e4m3_tensors')
assign = next(n for n in ast.walk(prepare) if isinstance(n, ast.Assign)
              and any(isinstance(t, ast.Name) and t.id == 'is_channel_scale' for t in n.targets))
expr = assign.value
class Shapes(ast.NodeTransformer):
    def visit_Attribute(self, node):
        if isinstance(node.value, ast.Name) and node.attr in ('shape', 'ndim') and node.value.id in ('scale', 'weight'):
            name = node.value.id + '_shape'
            value = ast.Name(name, ast.Load()) if node.attr == 'shape' else ast.Call(ast.Name('len', ast.Load()), [ast.Name(name, ast.Load())], [])
            return ast.copy_location(value, node)
        return self.generic_visit(node)
expr = Shapes().visit(expr)
fn = ast.FunctionDef(name='reference', args=ast.arguments(posonlyargs=[],
    args=[ast.arg(arg='scale_shape'), ast.arg(arg='weight_shape')], kwonlyargs=[],
    kw_defaults=[], defaults=[]), body=[ast.Return(expr)], decorator_list=[])
ns = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])), str(source), 'exec'), ns)

cases = []
def add(name, weight, scale):
    expected = ns['reference'](scale, weight)
    cases.append({'name': name, 'weight': weight, 'scale': scale, 'expected': expected})
for name, weight, scale in [
    ('tensor-scale', [8, 16], [1]), ('channel-scale', [8, 16], [8]),
    ('channel-singleton-tail', [8, 16, 32], [8, 1, 1]),
    ('channels-fewer-dimensions', [8, 16, 32], [8, 1]),
    ('wrong-channel-count', [8, 16], [7]), ('non-singleton-tail', [8, 16, 32], [8, 2]),
    ('rank-too-high', [8], [8, 1]), ('scalar-scale', [8, 16], []),
    ('empty-weight-shape', [], [1]), ('zero-channel', [0, 8], [0]),
]: add(name, weight, scale)
rng = random.Random(716391)
for seed in range(512):
    weight = [rng.randrange(0, 65) for _ in range(rng.randrange(0, 6))]
    rank = rng.randrange(0, 7)
    scale = [rng.randrange(0, 65) for _ in range(rank)]
    if seed % 3 == 0 and weight and scale:
        scale[0] = weight[0]
    if seed % 5 == 0 and len(scale) > 1:
        scale[1:] = [1] * (len(scale) - 1)
    add(f'seed-{seed}', weight, scale)
Path(sys.argv[1]).write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} channel-scale predicate cases from b13726')
