#!/usr/bin/env python3
"""Execute b13726 ModelBase._scale_is_trivial over scalar and shape cases."""
import ast
import copy
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

SOURCE = Path("/tmp/llama-ref/src/conversion/base.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body if isinstance(node, ast.ClassDef)
             and node.name == "ModelBase")
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef)
                            and node.name == "_scale_is_trivial"))
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
model = ast.ClassDef(name="Reference", bases=[], keywords=[], body=[method], decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[model], type_ignores=[])),
              str(SOURCE), "exec"), scope)

cases = [
    {"name": "empty-one", "numel": 0, "sum": 1.0},
    {"name": "scalar-one", "numel": 1, "sum": 1.0},
    {"name": "scalar-below-tolerance", "numel": 1, "sum": 1.0000009},
    {"name": "scalar-at-tolerance", "numel": 1, "sum": 1.000001},
    {"name": "scalar-zero", "numel": 1, "sum": 0.0},
    {"name": "vector-ones", "numel": 2, "sum": 2.0},
    {"name": "large-shape-unit-sum", "numel": 4096, "sum": 1.0},
]
rng = random.Random(114771)
for seed in range(512):
    cases.append({"name": f"seed-{seed}", "numel": rng.choice([0, 1, 2, 3, 8, 64, 4096]),
                  "sum": rng.choice([1.0, 1.0 + rng.uniform(-2e-6, 2e-6),
                                     rng.uniform(-10.0, 10.0), 0.0, -1.0])})

class Scale:
    def __init__(self, numel, total):
        self._numel = numel
        self._total = total

    def numel(self):
        return self._numel

    def float(self):
        return self

    def sum(self):
        return self._total

for case in cases:
    case["expected"] = scope["Reference"]()._scale_is_trivial(
        Scale(case["numel"], case["sum"]))
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} ModelBase scale-trivial cases from b13726")
