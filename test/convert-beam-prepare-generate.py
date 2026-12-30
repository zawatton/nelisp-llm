#!/usr/bin/env python3
"""Execute b13726 BeamModel.prepare_tensors against varied expert states."""
import ast
import copy
import json
import random
import sys
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/beam.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body
             if isinstance(node, ast.ClassDef) and node.name == "BeamModel")
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef)
                            and node.name == "prepare_tensors"))
method.returns = None
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
parent = ast.ClassDef(
    name="ReferenceParent", bases=[], keywords=[],
    body=[ast.FunctionDef(
        name="prepare_tensors",
        args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="self")],
                           kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=[ast.Pass()], decorator_list=[])], decorator_list=[])
beam = ast.ClassDef(name="ReferenceBeamModel",
                    bases=[ast.Name(id="ReferenceParent", ctx=ast.Load())],
                    keywords=[], body=[method], decorator_list=[])
module = ast.fix_missing_locations(ast.Module(body=[parent, beam], type_ignores=[]))

class Logger:
    @staticmethod
    def info(_message):
        pass

scope = {"logger": Logger}
exec(compile(module, str(SOURCE), "exec"), scope)
reference_method = scope["ReferenceBeamModel"].prepare_tensors

cases = [
    {"name": "empty", "entries": []},
    {"name": "single", "entries": [[2, "gate_proj", 1]]},
    {"name": "mixed-order", "entries": [[10, "up_proj", 3], [2, "gate_proj", 1],
                                             [1, "down_proj", 2], [2, "down_proj", 7]]},
    {"name": "lexical-layer-sort", "entries": [[10, "up_proj", 3], [2, "gate_proj", 1],
                                                   [1, "down_proj", 2]]},
]
projections = ["gate_proj", "up_proj", "down_proj"]
for seed in range(64):
    rng = random.Random(seed)
    for trial in range(24):
        entries = []
        for _ in range(rng.randrange(0, 17)):
            entries.append([rng.randrange(0, 24), rng.choice(projections),
                            rng.randrange(0, 33)])
        cases.append({"name": f"seed-{seed}-{trial}", "entries": entries})

for case in cases:
    model = scope["ReferenceBeamModel"]()
    model._experts = {}
    for block, projection, count in case["entries"]:
        model._experts.setdefault((block, projection), {})
        model._experts[(block, projection)].update({i: None for i in range(count)})
    try:
        reference_method(model)
        case["expected_error"] = None
    except Exception as error:
        case["expected_error"] = str(error)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} Beam prepare_tensors states from b13726 source")
