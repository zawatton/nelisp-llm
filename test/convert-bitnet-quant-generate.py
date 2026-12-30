#!/usr/bin/env python3
"""Execute b13726 BitnetModel.weight_quant on varied float32 tensor shapes."""
import ast
import copy
import json
import random
import sys
from pathlib import Path

import torch

SOURCE = Path("/tmp/llama-ref/src/conversion/bitnet.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body
             if isinstance(node, ast.ClassDef) and node.name == "BitnetModel")
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef) and node.name == "weight_quant"))
method.name = "weight_quant"
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
base = ast.ClassDef(name="ReferenceTextModel", bases=[], keywords=[], body=[ast.Pass()],
                    decorator_list=[])
model = ast.ClassDef(name="ReferenceBitnetModel", bases=[ast.Name(id="ReferenceTextModel", ctx=ast.Load())],
                     keywords=[], body=[method], decorator_list=[])
scope = {"torch": torch}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base, model], type_ignores=[])),
              str(SOURCE), "exec"), scope)

cases = [
    {"name": "scalar-shape-1x1", "weight": [[0.0]]},
    {"name": "tiny-scale", "weight": [[1e-7, -1e-7], [0.0, 2e-7]]},
    {"name": "symmetric-ternary", "weight": [[-3.0, -1.0], [1.0, 3.0]]},
    {"name": "three-dimensional", "weight": [[[0.125, -0.25], [0.5, -1.0]], [[1.5, -2.0], [2.5, -3.0]]]},
]

def shape_values(rng, shape):
    if len(shape) == 1:
        return [rng.uniform(-8, 8) for _ in range(shape[0])]
    return [shape_values(rng, shape[1:]) for _ in range(shape[0])]

for seed in range(64):
    rng = random.Random(seed)
    shape = rng.choice([(rng.randrange(1, 9),),
                        (rng.randrange(1, 5), rng.randrange(1, 5)),
                        (rng.randrange(1, 4), rng.randrange(1, 4), rng.randrange(1, 4))])
    values = shape_values(rng, shape)
    # Include zero and near-zero scales as well as ordinary signed weights.
    if seed % 7 == 0:
        values = [[v * 1e-8 for v in row] for row in values] if len(shape) == 2 else values
    cases.append({"name": f"seed-{seed}-shape-{len(shape)}d", "weight": values})

for case in cases:
    model = scope["ReferenceBitnetModel"]()
    tensor = torch.tensor(case["weight"], dtype=torch.float32)
    case["expected"] = model.weight_quant(tensor).tolist()

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} BitNet weight_quant tensor cases from b13726")
