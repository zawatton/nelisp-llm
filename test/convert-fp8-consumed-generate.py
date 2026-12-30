#!/usr/bin/env python3
"""Execute b13726's FP8 consumed-source-tensor removal loop."""
import ast
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/base.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
klass = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ModelBase')
prepare = next(n for n in klass.body if isinstance(n, ast.FunctionDef)
               and n.name == '_prepare_fp8_e4m3_tensors')
loop = next(n for n in prepare.body if isinstance(n, ast.For)
            and isinstance(n.iter, ast.Name) and n.iter.id == 'consumed')
method = ast.FunctionDef(name='run', args=ast.arguments(posonlyargs=[], args=[
    ast.arg(arg='self'), ast.arg(arg='consumed')], kwonlyargs=[], kw_defaults=[], defaults=[]),
    body=[loop, ast.Return(ast.Constant(None))], decorator_list=[])
# Return the model dictionary's insertion-ordered keys after executing the source loop.
method.body[-1] = ast.Return(ast.Call(ast.Name('list', ast.Load()), [
    ast.Call(ast.Attribute(ast.Attribute(ast.Name('self', ast.Load()), 'model_tensors', ast.Load()),
                           'keys', ast.Load()), [], [])], []))
class SourceModel:
    def __init__(self, names):
        self.model_tensors = dict.fromkeys(names)

scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
              str(source), 'exec'), scope)

cases = []
def add(label, names, consumed):
    names = list(dict.fromkeys(names))
    model = SourceModel(names)
    expected = scope['run'](model, consumed)
    cases.append({'name': label, 'names': names, 'consumed': consumed, 'expected': expected})

add('empty', [], [])
add('no-consumed', ['w', 's', 'input'], [])
add('remove-middle-keep-source-order', ['w0', 'scale0', 'w1', 'scale1'], ['scale0'])
add('remove-all', ['w0', 'w1'], ['w0', 'w1'])
add('ignore-absent', ['w0', 'w1'], ['missing'])
add('duplicate-consumed-name', ['w0', 's0', 'w1'], ['s0', 's0'])
add('duplicate-source-names-collapse-as-dict', ['w0', 's0', 'w0'], ['s0'])

for seed in (716461, 920377, 114301):
    rng = random.Random(seed)
    for index in range(128):
        names = [f'tensor.{rng.randrange(0, 64)}.{rng.choice(["weight", "scale", "input_scale", "bias"])}'
                 for _ in range(rng.randrange(0, 20))]
        names = list(dict.fromkeys(names))
        consumed = [rng.choice(names + [f'missing.{rng.randrange(64)}'])
                    for _ in range(rng.randrange(0, 24))] if names else []
        add(f'seed-{seed}-{index}', names, consumed)

Path(sys.argv[1]).write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} FP8 consumed-tensor cases from b13726 source')
