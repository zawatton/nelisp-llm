#!/usr/bin/env python3
"""Execute b13726's FP8 mapped-name preservation condition."""
import ast
import json
import random
import sys
from pathlib import Path
import gguf

source = Path('/tmp/llama-ref/src/conversion/base.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
klass = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ModelBase')
prepare = next(n for n in klass.body if isinstance(n, ast.FunctionDef) and n.name == '_prepare_fp8_e4m3_tensors')
branch = next(n for n in ast.walk(prepare) if isinstance(n, ast.If)
              and isinstance(n.test, ast.Call) and isinstance(n.test.func, ast.Name)
              and n.test.func.id == 'any' and "endswith('_norm.weight')" in ast.unparse(n.test))
condition = branch.test
class Rewrite(ast.NodeTransformer):
    def visit_Call(self, node):
        if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id == 'self' and node.func.attr == 'tensor_force_quant':
            return ast.copy_location(ast.Call(ast.Attribute(ast.Name('forced_types', ast.Load()), 'get', ast.Load()), [node.args[1]], []), node)
        return self.generic_visit(node)
condition = Rewrite().visit(condition)
method = ast.FunctionDef(name='run', args=ast.arguments(posonlyargs=[], args=[ast.arg(arg='new_names'), ast.arg(arg='forced_types')], kwonlyargs=[], kw_defaults=[], defaults=[]),
                         body=[ast.Return(condition)], decorator_list=[])
ns = {'gguf': gguf}
exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])), str(source), 'exec'), ns)
cases = []
def add(name, names, types):
    cases.append({'name':name, 'names':names, 'types':[(name, value.name if hasattr(value, 'name') else value) for name, value in types],
                  'expected':not ns['run'](names, dict(types))})
add('empty', [], [])
add('f8-single', ['blk.0.attn_q.weight'], [('blk.0.attn_q.weight', gguf.GGMLQuantizationType.F8_E4M3)])
add('f32-single', ['blk.0.attn_q.weight'], [('blk.0.attn_q.weight', gguf.GGMLQuantizationType.F32)])
add('norm-discard', ['blk.0.attn_norm.weight'], [('blk.0.attn_norm.weight', gguf.GGMLQuantizationType.F8_E4M3)])
add('mixed-discard', ['blk.0.attn_q.weight', 'blk.0.attn_k.weight'], [('blk.0.attn_q.weight', gguf.GGMLQuantizationType.F8_E4M3), ('blk.0.attn_k.weight', gguf.GGMLQuantizationType.Q8_0)])
add('multiple-f8', ['blk.0.attn_q.weight', 'blk.0.attn_k.weight'], [('blk.0.attn_q.weight', gguf.GGMLQuantizationType.F8_E4M3), ('blk.0.attn_k.weight', gguf.GGMLQuantizationType.F8_E4M3)])
add('missing-type', ['blk.0.attn_q.weight'], [])
rng = random.Random(716393)
for seed in range(512):
    names = [f'blk.{rng.randrange(8)}.{rng.choice(["attn_q", "attn_k", "ffn_up", "attn_norm"])}.weight' for _ in range(rng.randrange(0, 7))]
    types = [(name, rng.choice([gguf.GGMLQuantizationType.F8_E4M3, gguf.GGMLQuantizationType.F32,
                                gguf.GGMLQuantizationType.Q8_0, False])) for name in names if rng.randrange(5)]
    add(f'seed-{seed}', names, types)
Path(sys.argv[1]).write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} FP8 preserve-decision cases from b13726')
