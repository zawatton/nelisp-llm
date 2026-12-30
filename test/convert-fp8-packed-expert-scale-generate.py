#!/usr/bin/env python3
"""Execute b13726's packed-expert FP8 scale repeat-count branch."""
import ast
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

source = Path('/tmp/llama-ref/src/conversion/base.py')
tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
klass = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ModelBase')
prepare = next(n for n in klass.body if isinstance(n, ast.FunctionDef)
               and n.name == '_prepare_fp8_e4m3_tensors')
loop = next(n for n in ast.walk(prepare) if isinstance(n, ast.For)
            and ast.unparse(n.target).strip('()') == 'new_name, target_scale'
            and any(isinstance(target, ast.Name) and target.id == 'n_scales'
                    for child in ast.walk(n) if isinstance(child, ast.Assign)
                    for target in child.targets))
assignments = {target.id: node for node in ast.walk(loop) if isinstance(node, ast.Assign)
               for target in node.targets if isinstance(target, ast.Name)
               and target.id in {'mapped', 'is_packed_expert', 'n_scales'}}
block = [assignments[name] for name in ('mapped', 'is_packed_expert', 'n_scales')]

class FakeTensorMap:
    def __init__(self, mapped_type):
        self.mapped_type = mapped_type

    def get_type_and_name(self, _name, try_suffixes):
        assert try_suffixes == ('.weight',)
        return None if self.mapped_type is None else (self.mapped_type, 'mapped-name')

class FakeModel:
    def __init__(self, mapped_type):
        values = {name: name for name in ('FFN_GATE_EXP', 'FFN_UP_EXP', 'FFN_DOWN_EXP')}
        self.tensor_map = FakeTensorMap(values.get(mapped_type, mapped_type))

method = ast.FunctionDef(name='run', args=ast.arguments(posonlyargs=[], args=[
    ast.arg(arg='self'), ast.arg(arg='shape'), ast.arg(arg='new_name')],
    kwonlyargs=[], kw_defaults=[], defaults=[]),
    body=block + [ast.Return(ast.Name('n_scales', ast.Load()))], decorator_list=[])
gguf = SimpleNamespace(MODEL_TENSOR=SimpleNamespace(
    FFN_GATE_EXP='FFN_GATE_EXP', FFN_UP_EXP='FFN_UP_EXP', FFN_DOWN_EXP='FFN_DOWN_EXP'))
ns = {'gguf': gguf}
exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
              str(source), 'exec'), ns)

def decide(shape, mapped_type):
    return ns['run'](FakeModel(mapped_type), shape, 'layers.0.ffn_gate_exps.weight')

cases = []
def add(label, shape, mapped_type):
    cases.append({'name': label, 'shape': shape, 'mapped_type': mapped_type,
                  'expected': decide(shape, mapped_type)})

for tensor_type in ('FFN_GATE_EXP', 'FFN_UP_EXP', 'FFN_DOWN_EXP'):
    add(f'packed-{tensor_type.lower()}', [7, 11, 13], tensor_type)
add('non-expert-type', [7, 11, 13], 'ATTN_Q')
add('unmapped-type', [7, 11, 13], None)
add('rank-two-packed-type', [7, 11], 'FFN_GATE_EXP')
add('rank-four-packed-type', [7, 11, 13, 17], 'FFN_UP_EXP')
add('rank-one-packed-type', [7], 'FFN_DOWN_EXP')
add('zero-experts', [0, 11, 13], 'FFN_GATE_EXP')

rng = random.Random(716419)
for seed in (716419, 920333, 114257):
    rng.seed(seed)
    for index in range(128):
        shape = [rng.randrange(0, 65) for _ in range(rng.randrange(0, 6))]
        mapped_type = rng.choice((None, 'FFN_GATE_EXP', 'FFN_UP_EXP', 'FFN_DOWN_EXP',
                                  'FFN_GATE_SHEXP', 'FFN_UP', 'ATTN_Q', 'OUTPUT'))
        add(f'seed-{seed}-{index}', shape, mapped_type)

Path(sys.argv[1]).write_text(json.dumps(cases, separators=(',', ':')), encoding='utf-8')
print(f'generated {len(cases)} packed-expert FP8 scale-count cases from b13726')
