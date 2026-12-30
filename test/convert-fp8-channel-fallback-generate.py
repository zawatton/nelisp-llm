#!/usr/bin/env python3
"""Execute b13726's FP8 channel-scale fallback condition."""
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
branch = next(n for n in ast.walk(prepare) if isinstance(n, ast.If)
              and 'len(transformed)' in ast.unparse(n.test)
              and 'len(new_names)' in ast.unparse(n.test))
method = ast.FunctionDef(name='run', args=ast.arguments(posonlyargs=[], args=[
    ast.arg(arg='transformed'), ast.arg(arg='new_names')], kwonlyargs=[], kw_defaults=[], defaults=[]),
    body=[ast.Return(branch.test)], decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
              str(source), 'exec'), scope)

cases = []
def add(label, transformed, new_names):
    cases.append({'name': label, 'transformed': transformed, 'new_names': new_names,
                  'expected': bool(scope['run'](transformed, new_names))})

add('none-always-falls-back', None, ['q', 'k'])
add('same-empty-length-is-valid', [], [])
add('empty-result-for-nonempty-mapping-falls-back', [], ['q'])
add('matching-transformed-count-is-valid', ['qscale', 'kscale'], ['q', 'k'])
add('short-transformed-count-falls-back', ['qscale'], ['q', 'k'])
add('long-transformed-count-falls-back', ['qscale', 'kscale', 'vscale'], ['q', 'k'])

for seed in (716477, 920393, 114317):
    rng = random.Random(seed)
    for index in range(128):
        new_names = [f'mapped.{rng.randrange(64)}' for _ in range(rng.randrange(0, 10))]
        transformed = None if rng.randrange(5) == 0 else [
            [rng.uniform(-2.0, 2.0) for _ in range(rng.randrange(0, 5))]
            for _ in range(rng.randrange(0, 10))]
        add(f'seed-{seed}-{index}', transformed, new_names)

Path(sys.argv[1]).write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} FP8 channel-scale fallback cases from b13726')
