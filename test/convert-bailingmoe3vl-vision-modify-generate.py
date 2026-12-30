#!/usr/bin/env python3
"""Execute b13726 BailingMoeV3VLVisionModel.modify_tensors branches."""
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
                            if isinstance(node, ast.FunctionDef) and node.name == "modify_tensors"))
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
base = ast.ClassDef(name="ReferenceQwenVisionModel", bases=[], keywords=[], body=[
    ast.FunctionDef(name="modify_tensors", args=ast.arguments(posonlyargs=[],
        args=[ast.arg(arg="self"), ast.arg(arg="data_torch"), ast.arg(arg="name"), ast.arg(arg="bid")],
        kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=[ast.Expr(value=ast.Yield(value=ast.Tuple(elts=[ast.Name(id="name", ctx=ast.Load()),
            ast.Name(id="data_torch", ctx=ast.Load())], ctx=ast.Load())))], decorator_list=[])
], decorator_list=[])
model = ast.ClassDef(name="ReferenceBailingMoeV3VLVisionModel",
                     bases=[ast.Name(id="ReferenceQwenVisionModel", ctx=ast.Load())],
                     keywords=[], body=[method], decorator_list=[])
scope = {"Qwen3VLVisionModel": None}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base, model], type_ignores=[])),
              str(SOURCE), "exec"), scope)
scope["Qwen3VLVisionModel"] = scope["ReferenceQwenVisionModel"]

cases = [
    {"name": "projector-mm0", "tensor": "mm.0.weight", "data": [[1, 2], [3, 4]]},
    {"name": "projector-mm2", "tensor": "mm.2.bias", "data": [1, 2]},
    {"name": "merger-norm-weight", "tensor": "visual.merger.norm.weight", "data": [1, 2]},
    {"name": "merger-norm-bias", "tensor": "visual.merger.norm.bias", "data": [3, 4]},
    {"name": "parent-fallback", "tensor": "visual.patch_embed.proj.bias", "data": [5, 6]},
]
for seed in range(64):
    rng = random.Random(seed)
    name = rng.choice([f"mm.0.{rng.choice(['weight', 'bias'])}",
                       f"mm.2.{rng.choice(['weight', 'bias'])}",
                       f"visual.merger.norm.{rng.choice(['weight', 'bias'])}",
                       "visual.patch_embed.proj.bias", "visual.encoder.layers.0.norm.weight"])
    data = [rng.randrange(-10, 11) for _ in range(rng.randrange(1, 8))]
    cases.append({"name": f"seed-{seed}", "tensor": name, "data": data})

for case in cases:
    instance = scope["ReferenceBailingMoeV3VLVisionModel"]()
    instance.hparams_vision = {"disable_merger_proj": True, "out_hidden_size": 64}
    outputs = list(instance.modify_tensors(case["data"], case["tensor"], None))
    case["expected"] = [{"name": name, "data": data} for name, data in outputs]

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} BailingMoeV3VL vision-modify cases from b13726")
