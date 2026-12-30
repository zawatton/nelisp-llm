#!/usr/bin/env python3
"""Execute the b13726 Qwen3VLVisionModel.__init__ method against config cases."""
import ast
import copy
import json
import random
import sys
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/qwen3vl.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body if isinstance(node, ast.ClassDef)
             and node.name == "Qwen3VLVisionModel")
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef) and node.name == "__init__"))
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
base = ast.ClassDef(name="ReferenceMmprojModel", bases=[], keywords=[], body=[
    ast.FunctionDef(name="__init__", args=ast.arguments(posonlyargs=[],
        args=[ast.arg(arg="self")], vararg=ast.arg(arg="args"),
        kwarg=ast.arg(arg="kwargs"), kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=[ast.Assign(targets=[ast.Attribute(value=ast.Name(id="self", ctx=ast.Load()),
            attr="hparams_vision", ctx=ast.Store())],
            value=ast.Call(func=ast.Attribute(value=ast.Name(id="kwargs", ctx=ast.Load()),
                attr="get", ctx=ast.Load()), args=[ast.Constant(value="vision")], keywords=[])),
              ast.Pass()], decorator_list=[])
], decorator_list=[])
model = ast.ClassDef(name="ReferenceQwen3VLVisionModel",
                     bases=[ast.Name(id="ReferenceMmprojModel", ctx=ast.Load())],
                     keywords=[], body=[method], decorator_list=[])
logger = type("Logger", (), {"info": staticmethod(lambda *_args: None)})()
scope = {"logger": logger}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base, model], type_ignores=[])),
              str(SOURCE), "exec"), scope)

cases = [
    {"name": "absent-config", "vision": None},
    {"name": "empty-config", "vision": {}},
    {"name": "defaults", "vision": {"depth": 2}},
    {"name": "explicit-image-size", "vision": {"image_size": 0, "depth": 2}},
    {"name": "null-image-size", "vision": {"image_size": None, "depth": 2}},
    {"name": "deepstack-first-last", "vision": {"depth": 4, "deepstack_visual_indexes": [0, 3]}},
    {"name": "deepstack-negative", "vision": {"depth": 4, "deepstack_visual_indexes": [-1, -4]}},
    {"name": "deepstack-bool-index", "vision": {"depth": 3, "deepstack_visual_indexes": [True, False]}},
    {"name": "deepstack-out-of-range", "vision": {"depth": 2, "deepstack_visual_indexes": [2]}},
    {"name": "deepstack-invalid-index", "vision": {"depth": 2, "deepstack_visual_indexes": [1.0]}},
    {"name": "depth-numeric-string", "vision": {"depth": "3", "num_heads": 12}},
    {"name": "depth-float", "vision": {"depth": 3.9}},
]
rng = random.Random(817230)
for seed in range(512):
    depth = rng.choice([None, False, True, 0, 1, 2, 4, 8, -1, -2, 2.9, "0", "3", " 4 ", "bad", [], {}])
    indexes = rng.choice([None, [], [0], [1], [-1], [0, 2], [True], [False], [4], [1.0]])
    vision = {}
    if rng.randrange(4): vision["depth"] = depth
    if rng.randrange(3): vision["deepstack_visual_indexes"] = indexes
    if rng.randrange(2): vision["num_heads"] = rng.choice([None, 0, 8, 16, "12"])
    if rng.randrange(2): vision["image_size"] = rng.choice([None, 0, 224, False])
    if rng.randrange(2): vision["num_position_embeddings"] = rng.choice([1, 4, 196, 256, 2304, 0])
    if rng.randrange(2): vision["patch_size"] = rng.choice([1, 2, 14, 16, 32])
    cases.append({"name": f"seed-{seed}", "vision": vision})

for case in cases:
    instance = scope["ReferenceQwen3VLVisionModel"].__new__(scope["ReferenceQwen3VLVisionModel"])
    try:
        instance.__init__(vision=copy.deepcopy(case["vision"]))
        case["expected"] = None if instance.hparams_vision is None else {
            "vision": instance.hparams_vision, "mask": instance.is_deepstack_layers}
    except Exception as error:  # preserve the reference type and message for comparison
        case["expected_error"] = f"{type(error).__name__}: {error}"

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} Qwen3VL vision-init cases from b13726")
