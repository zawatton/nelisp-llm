#!/usr/bin/env python3
"""Execute b13726 BailingMoeV3VLVisionModel.__init__ config checks."""
import ast
import copy
import json
import random
import sys
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/bailingmoe3.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body if isinstance(node, ast.ClassDef)
             and node.name == "BailingMoeV3VLVisionModel")
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef) and node.name == "__init__"))
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
base = ast.ClassDef(name="ReferenceQwenVisionModel", bases=[], keywords=[], body=[
    ast.FunctionDef(name="__init__", args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="self")],
        vararg=ast.arg(arg="args"), kwarg=ast.arg(arg="kwargs"), kwonlyargs=[],
        kw_defaults=[], defaults=[]), body=[ast.Pass()], decorator_list=[])
], decorator_list=[])
model = ast.ClassDef(name="ReferenceBailingMoeV3VLVisionModel",
                     bases=[ast.Name(id="ReferenceQwenVisionModel", ctx=ast.Load())],
                     keywords=[], body=[method], decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base, model], type_ignores=[])),
              str(SOURCE), "exec"), scope)

cases = [{"name": "missing-vision-config", "vision": None},
         {"name": "merger-enabled", "vision": {"disable_merger_proj": False, "out_hidden_size": 128}},
         {"name": "missing-output-size", "vision": {"disable_merger_proj": True}},
         {"name": "null-output-size", "vision": {"disable_merger_proj": True, "out_hidden_size": None}}]
for seed in range(64):
    rng = random.Random(seed)
    vision = {"disable_merger_proj": rng.choice([True, False, 1, None]),
              "out_hidden_size": rng.choice([None, 32, 64, 128, 256])}
    cases.append({"name": f"seed-{seed}", "vision": vision})

for case in cases:
    model_class = scope["ReferenceBailingMoeV3VLVisionModel"]
    instance = model_class.__new__(model_class)
    instance.hparams_vision = case["vision"]
    try:
        instance.__init__()
        case["expected"] = instance.image_emb_dim
    except (AssertionError, ValueError) as error:
        case["expected_error"] = (type(error).__name__ if isinstance(error, AssertionError)
                                  else f"{type(error).__name__}: {error}")

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} BailingMoeV3VL vision-init cases from b13726")
