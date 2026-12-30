#!/usr/bin/env python3
"""Execute b13726's compressed-tensors NVFP4 rename loop on ordered maps."""
import ast
import json
import random
import sys
from pathlib import Path

source = Path('/tmp/llama-ref/src/conversion/base.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
klass = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ModelBase')
prepare = next(n for n in klass.body if isinstance(n, ast.FunctionDef) and n.name == 'prepare_tensors')
branch = next(n for n in ast.walk(prepare) if isinstance(n, ast.If)
              and isinstance(n.test, ast.Name) and n.test.id == 'nvfp4_compressed_tensors'
              and any(isinstance(x, ast.FunctionDef) and x.name == 'inverse_scale' for x in n.body))
body = [n for n in branch.body if isinstance(n, (ast.FunctionDef, ast.For))]
method = ast.FunctionDef(name='run', args=ast.arguments(posonlyargs=[],
    args=[ast.arg(arg='self')], kwonlyargs=[], kw_defaults=[], defaults=[]),
    body=body + [ast.Return(ast.Name('self', ast.Load()))], decorator_list=[])
wrapper = ast.ClassDef(name='Reference', bases=[], keywords=[], body=[method], decorator_list=[])
class Loader:
    def __init__(self, name): self.name = name
    def __call__(self): return Scale(2.0)
class Scale:
    def __init__(self, value): self.value = value
    def float(self): return self
    def __rtruediv__(self, other): return other / self.value
class LazyTorchTensor:
    @staticmethod
    def to_eager(value): return value
scope = {'LazyTorchTensor': LazyTorchTensor}
exec(compile(ast.fix_missing_locations(ast.Module(body=[wrapper], type_ignores=[])), str(source), 'exec'), scope)

def oracle(names):
    model = scope['Reference']()
    model.model_tensors = {name: Loader(name) for name in names}
    model.run()
    result = []
    for name, value in model.model_tensors.items():
        if isinstance(value, Loader): result.append([name, 'plain', value.name])
        else: result.append([name, 'inverse', value.__closure__[0].cell_contents.name])
    return result

cases = []
def add(name, names): cases.append({'name':name, 'names':names, 'expected':oracle(names)})
add('empty', [])
add('packed-moves', ['layers.0.weight_packed'])
add('packed-target-exists', ['layers.0.weight_packed', 'layers.0.weight'])
add('global-weight-scale', ['layers.0.weight_global_scale'])
add('global-weight-scale-target-exists', ['layers.0.weight_global_scale', 'layers.0.weight_scale_2'])
add('global-input-scale', ['layers.0.input_global_scale'])
add('global-input-scale-target-exists', ['layers.0.input_global_scale', 'layers.0.input_scale'])
add('mixed-order', ['a.weight_global_scale', 'b.weight_packed', 'a.weight_packed', 'a.weight_scale_2', 'b.input_global_scale'])
add('multiple-substrings', ['x.weight_global_scale.mid.weight_global_scale'])
rng = random.Random(716396)
for seed in range(512):
    names = []
    for _ in range(rng.randrange(0, 9)):
        prefix = f'model.layers.{rng.randrange(5)}.{rng.choice(["mlp.experts.0", "mlp.experts.1", "attn_q"])}'
        suffix = rng.choice(['.weight_packed', '.weight_global_scale', '.input_global_scale', '.weight', '.input_scale', '.weight_scale_2', '.other'])
        name = prefix + suffix
        if name not in names: names.append(name)
        if rng.randrange(4) == 0:
            target = (name[:-len('_packed')] if name.endswith('.weight_packed') else
                      name.replace('.weight_global_scale', '.weight_scale_2') if name.endswith('.weight_global_scale') else
                      name.replace('.input_global_scale', '.input_scale') if name.endswith('.input_global_scale') else None)
            if target and target not in names: names.append(target)
    add(f'seed-{seed}', names)
Path(sys.argv[1]).write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} NVFP4 compressed-name states from b13726')
