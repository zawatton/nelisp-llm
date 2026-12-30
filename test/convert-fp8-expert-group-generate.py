#!/usr/bin/env python3
"""Execute b13726's FP8 expert-group consistency pass."""
import ast
import json
import random
import re
import sys
from pathlib import Path
from types import SimpleNamespace

source = Path('/tmp/llama-ref/src/conversion/base.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
klass = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ModelBase')
prepare = next(n for n in klass.body if isinstance(n, ast.FunctionDef)
               and n.name == '_prepare_fp8_e4m3_tensors')
group_loop = next(n for n in prepare.body if isinstance(n, ast.For)
                  and ast.unparse(n.target) == 'names'
                  and ast.unparse(n.iter) == 'expert_groups.values()')
expert_pattern_assignment = next(n for n in prepare.body if isinstance(n, ast.Assign)
                                 and any(isinstance(target, ast.Name)
                                         and target.id == 'expert_pattern'
                                         for target in n.targets))
expert_pattern_source = ast.literal_eval(expert_pattern_assignment.value.args[0])

class FakeTensor:
    def __init__(self, dtype, shape=()):
        self.dtype = dtype
        self.shape = tuple(shape)
        self.cast = False

    def float(self):
        value = FakeTensor('float32', self.shape)
        value.cast = True
        return value

class Factory:
    def __init__(self, dtype):
        self.dtype = dtype

    def __call__(self):
        return FakeTensor(self.dtype)

class FakeModel:
    def __init__(self, dtypes):
        self.model_tensors = {name: Factory(dtype) for name, dtype in dtypes.items()}
        self._fp8_e4m3_preserved = set()

def execute(case):
    dtypes = {name: dtype for name, dtype in case['dtypes']}
    model = FakeModel(dtypes)
    model._fp8_e4m3_preserved = set(case['preserved'])
    expert_pattern = re.compile(expert_pattern_source)
    groups = {}
    for name in case['names']:
        match = expert_pattern.search(name)
        if match and name.endswith('.weight'):
            groups.setdefault(name[:match.end(1)], []).append(name)
    candidates = {name: (None, FakeTensor(dtype, [size]))
                  for name, size in case['candidates']
                  for dtype in [dtypes[name]]}
    weight_dtypes = {}
    scaled_weights = set(case['scaled'])
    fn = ns['run']
    fn(model, groups, weight_dtypes, scaled_weights, candidates)
    dequantized = [name for name, factory in model.model_tensors.items()
                   if factory().cast]
    return {'candidates': sorted(candidates), 'preserved': sorted(model._fp8_e4m3_preserved),
            'dequantized': sorted(dequantized)}

method = ast.FunctionDef(name='run', args=ast.arguments(posonlyargs=[], args=[
    ast.arg(arg='self'), ast.arg(arg='expert_groups'), ast.arg(arg='weight_dtypes'),
    ast.arg(arg='scaled_weights'), ast.arg(arg='candidates')], kwonlyargs=[], kw_defaults=[], defaults=[]),
    body=[group_loop, ast.Return(ast.Constant(None))], decorator_list=[])
ns = {'torch': SimpleNamespace(float8_e4m3fn='float8_e4m3fn'), 'prod': __import__('math').prod}
exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
              str(source), 'exec'), ns)

cases = []
def add(label, rows, scaled=(), preserved=None):
    # rows: (expert index, projection, dtype, scale size or None)
    names, dtypes, candidates = [], [], []
    for expert, projection, dtype, scale_size in rows:
        name = f'model.layers.0.mlp.experts.{expert}.{projection}.weight'
        names.append(name)
        dtypes.append((name, dtype))
        if scale_size is not None:
            candidates.append((name, scale_size))
    if preserved is None:
        preserved = [name for name, _ in candidates]
    scaled_names = [names[i] for i in scaled]
    case = {'name': label, 'names': names, 'dtypes': dtypes, 'scaled': scaled_names,
            'candidates': candidates, 'preserved': preserved}
    case['expected'] = execute(case)
    cases.append(case)

F8 = 'float8_e4m3fn'
add('all-fp8-unscaled-skips-group-check', [(0, 'gate_proj', F8, 1), (1, 'gate_proj', F8, None)])
add('all-fp8-scaled-missing-candidate-fallback', [(0, 'gate_proj', F8, 1), (1, 'gate_proj', F8, None)], scaled=(0,))
add('mixed-dtype-missing-candidate-fallback', [(0, 'gate_proj', F8, 1), (1, 'gate_proj', 'float16', None)])
add('matching-scales-preserve', [(0, 'gate_proj', F8, 8), (1, 'gate_proj', F8, 8)], scaled=(0,))
add('same-projection-scale-count-mismatch', [(0, 'gate_proj', F8, 8), (1, 'gate_proj', F8, 16)], scaled=(0,))
add('different-projections-have-independent-counts', [(0, 'gate_proj', F8, 8), (1, 'up_proj', 'float16', 16)], scaled=(0,))
add('fallback-only-dequantizes-unscaled-weights', [(0, 'gate_proj', F8, 8), (1, 'gate_proj', 'float16', None)], scaled=(0,))
add('no-fp8-does-not-change-group', [(0, 'gate_proj', 'float16', 4), (1, 'gate_proj', 'bfloat16', None)])
add('empty-candidate-set-fallback', [(0, 'gate_proj', F8, None), (1, 'gate_proj', 'float16', None)], scaled=(0,), preserved=[])

projection_names = ('gate_proj', 'up_proj', 'down_proj', 'q_proj', 'k_proj')
dtypes = (F8, 'float16', 'bfloat16', 'float32')
scale_sizes = (1, 2, 4, 8, 16, 32, 64, None)
for seed in (716401, 920317, 114239):
    rng = random.Random(seed)
    for index in range(128):
        rows = []
        for expert in range(rng.randrange(1, 7)):
            for projection in rng.sample(projection_names, rng.randrange(1, len(projection_names) + 1)):
                dtype = rng.choice(dtypes)
                size = rng.choice(scale_sizes)
                rows.append((expert, projection, dtype, size))
        scaled = tuple(i for i in range(len(rows)) if rng.randrange(4) == 0)
        add(f'seed-{seed}-{index}', rows, scaled)

Path(sys.argv[1]).write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} FP8 expert-group cases from b13726')
