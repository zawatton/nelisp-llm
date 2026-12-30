#!/usr/bin/env python3
"""Execute b13726 BailingMoeV3Model.prepare_tensors on expert caches."""
import ast
import copy
import json
import random
import sys
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/bailingmoe3.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "BailingMoeV3Model")
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef) and node.name == "prepare_tensors"))
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
base = ast.ClassDef(name="ReferenceTextModel", bases=[], keywords=[], body=[
    ast.FunctionDef(name="prepare_tensors", args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="self")],
        kwonlyargs=[], kw_defaults=[], defaults=[]), body=[ast.Pass()], decorator_list=[])
], decorator_list=[])
model = ast.ClassDef(name="ReferenceBailingMoeV3Model", bases=[ast.Name(id="ReferenceTextModel", ctx=ast.Load())],
                     keywords=[], body=[method], decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base, model], type_ignores=[])),
              str(SOURCE), "exec"), scope)

cases = [{"name": "none", "experts": None}, {"name": "empty-list", "experts": []},
         {"name": "empty-layers", "experts": [[], []]}]
for seed in range(64):
    rng = random.Random(seed)
    layers = rng.randrange(1, 6)
    experts = []
    for layer in range(layers):
        names = [f"model.layers.{layer}.mlp.experts.{expert}.{projection}.weight"
                 for expert in range(rng.randrange(0, 5))
                 for projection in ("down_proj", "gate_proj", "up_proj")]
        rng.shuffle(names)
        experts.append(names[:rng.randrange(len(names) + 1)])
    cases.append({"name": f"seed-{seed}-layers-{layers}", "experts": experts})

for case in cases:
    instance = scope["ReferenceBailingMoeV3Model"]()
    experts = case["experts"]
    instance._experts = (None if experts is None else
                         [{name: object() for name in layer} for layer in experts])
    try:
        instance.prepare_tensors()
        case["expected"] = "ok"
    except ValueError as error:
        case["expected"] = "ValueError: " + str(error)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} BailingMoeV3 prepare_tensors cases from b13726")
