#!/usr/bin/env python3
"""Execute b13726 BailingMoeV3VLVisionModel.filter_tensors."""
import ast
import copy
import json
import random
import sys
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/bailingmoe3.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body
             if isinstance(node, ast.ClassDef) and node.name == "BailingMoeV3VLVisionModel")
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef) and node.name == "filter_tensors"))
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
parent = ast.ClassDef(name="ReferenceQwen3VLVisionModel", bases=[], keywords=[], body=[
    ast.FunctionDef(name="filter_tensors", args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="cls"),
        ast.arg(arg="item")], kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=[ast.Return(value=ast.Name(id="item", ctx=ast.Load()))],
        decorator_list=[ast.Name(id="classmethod", ctx=ast.Load())])
], decorator_list=[])
mmproj = ast.ClassDef(name="ReferenceMmprojModel", bases=[], keywords=[], body=[
    ast.FunctionDef(name="filter_tensors", args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="item")],
        kwonlyargs=[], kw_defaults=[], defaults=[]), body=[ast.Return(value=ast.Name(id="item", ctx=ast.Load()))],
        decorator_list=[])
], decorator_list=[])
model = ast.ClassDef(name="ReferenceBailingMoeV3VLVisionModel",
                     bases=[ast.Name(id="ReferenceQwen3VLVisionModel", ctx=ast.Load())],
                     keywords=[], body=[method], decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[parent, mmproj, model], type_ignores=[])),
              str(SOURCE), "exec"), scope)
scope["MmprojModel"] = scope["ReferenceMmprojModel"]

cases = [
    {"name": "skip-lm-head", "tensor": "lm_head.weight"},
    {"name": "projector-map", "tensor": "linear_proj.2.bias"},
    {"name": "visual-wrapper", "tensor": "model.visual.patch_embed.weight"},
    {"name": "visual-keep", "tensor": "visual.merger.norm.weight"},
    {"name": "unrelated-skip", "tensor": "model.layers.0.weight"},
    {"name": "projector-bad-shape", "tensor": "linear_proj.2.0.bias"},
    {"name": "projector-bad-index", "tensor": "linear_proj.x.weight"},
]
for seed in range(64):
    rng = random.Random(seed)
    tensor = rng.choice([f"linear_proj.{rng.randrange(0, 5)}.{rng.choice(['weight','bias'])}",
                         f"model.visual.block.{rng.randrange(0, 32)}.weight",
                         f"visual.merger.{rng.choice(['norm','linear'])}.weight",
                         f"lm_head.{rng.choice(['weight','bias'])}", "text_config.hidden_size"])
    cases.append({"name": f"seed-{seed}", "tensor": tensor})

for case in cases:
    instance = scope["ReferenceBailingMoeV3VLVisionModel"]()
    try:
        result = instance.filter_tensors((case["tensor"], "gen-marker"))
        case["expected"] = None if result is None else result[0]
    except ValueError as error:
        case["expected_error"] = type(error).__name__

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} BailingMoeV3 vision filter cases from b13726")
