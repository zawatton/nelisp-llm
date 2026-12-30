#!/usr/bin/env python3
"""Execute b13726 Baichuan reshape and permutation helpers with NumPy tensors."""
import ast
import copy
import json
import random
import sys
from pathlib import Path

import numpy as np

SOURCE = Path("/tmp/llama-ref/src/conversion/baichuan.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body
             if isinstance(node, ast.ClassDef) and node.name == "BaichuanModel")
names = ("_reverse_hf_permute", "_reverse_hf_permute_part", "_reverse_hf_part")
methods = [copy.deepcopy(next(node for node in klass.body
                              if isinstance(node, ast.FunctionDef) and node.name == name))
           for name in names]
for method in methods:
    for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
        argument.annotation = None
    method.returns = None
base = ast.ClassDef(name="ReferenceTextModel", bases=[], keywords=[], body=[ast.Pass()], decorator_list=[])
model = ast.ClassDef(name="ReferenceBaichuanModel", bases=[ast.Name(id="ReferenceTextModel", ctx=ast.Load())],
                     keywords=[], body=methods, decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base, model], type_ignores=[])),
              str(SOURCE), "exec"), scope)

class Tensor:
    def __init__(self, values):
        self.array = np.asarray(values)
    @property
    def shape(self):
        return self.array.shape
    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        return Tensor(self.array.reshape(shape))
    def swapaxes(self, axis1, axis2):
        return Tensor(self.array.swapaxes(axis1, axis2))

def nested(shape, seed):
    count = int(np.prod(shape))
    return np.arange(seed, seed + count).reshape(shape).tolist()

cases = [
    {"name": "direct-1d", "method": names[0], "shape": [8], "n_head": 2, "n_kv_head": None},
    {"name": "direct-2d", "method": names[0], "shape": [16, 3], "n_head": 2, "n_kv_head": None},
    {"name": "kv-head-ratio", "method": names[0], "shape": [16, 2, 3], "n_head": 4, "n_kv_head": 2},
    {"name": "permute-part", "method": names[1], "shape": [24, 2], "n_head": 2,
     "n_kv_head": None, "n_part": 1},
    {"name": "raw-part", "method": names[2], "shape": [12, 2, 2], "n_part": 2},
]
for seed in range(64):
    rng = random.Random(seed)
    method = rng.choice(names)
    tail = [rng.randrange(1, 5) for _ in range(rng.randrange(0, 3))]
    if method == names[2]:
        shape = [rng.randrange(1, 8) * 3, *tail]
        case = {"method": method, "shape": shape, "n_part": rng.randrange(0, 3)}
    else:
        n_head = rng.randrange(1, 5)
        n_kv = rng.choice([None, 1, n_head])
        effective = n_head // n_kv if n_kv not in (None, n_head) else n_head
        rows_per = rng.randrange(1, 4)
        chunk = effective * 2 * rows_per
        if method == names[1]:
            case = {"method": method, "shape": [chunk * 3, *tail], "n_head": n_head,
                    "n_kv_head": n_kv, "n_part": rng.randrange(0, 3)}
        else:
            case = {"method": method, "shape": [chunk, *tail], "n_head": n_head, "n_kv_head": n_kv}
    case["name"] = f"seed-{seed}-{method}"
    cases.append(case)

for case in cases:
    weights = nested(case["shape"], len(cases))
    instance = scope["ReferenceBaichuanModel"]()
    method = getattr(instance, case["method"])
    try:
        if case["method"] == names[0]:
            result = method(Tensor(weights), case["n_head"], case.get("n_kv_head"))
        elif case["method"] == names[1]:
            result = method(Tensor(weights), case["n_part"], case["n_head"], case.get("n_kv_head"))
        else:
            result = method(Tensor(weights), case["n_part"])
        case["weights"] = weights
        case["expected"] = result.array.tolist()
    except Exception as error:
        case["expected_error"] = type(error).__name__

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} Baichuan permutation cases from b13726")
