#!/usr/bin/env python3
"""Execute the FP8 scale-to-weight name resolution from b13726 source."""
import ast
import copy
import json
import random
import sys
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/base.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body if isinstance(node, ast.ClassDef)
             and node.name == "ModelBase")
prepare = next(node for node in klass.body if isinstance(node, ast.FunctionDef)
               and node.name == "_prepare_fp8_e4m3_tensors")
scale_loop = next(node for node in prepare.body if isinstance(node, ast.For)
                  and isinstance(node.target, ast.Name) and node.target.id == "scale_name")
body = [copy.deepcopy(node) for node in scale_loop.body[:3]]

class ReplaceContinue(ast.NodeTransformer):
    def visit_Continue(self, node):
        return ast.Return(value=ast.Constant(value=None))

body = [ReplaceContinue().visit(node) for node in body]
body.append(ast.Return(value=ast.Name("weight_name", ast.Load())))
method = ast.FunctionDef(name="run", args=ast.arguments(posonlyargs=[],
    args=[ast.arg(arg="self"), ast.arg(arg="scale_name")], kwonlyargs=[],
    kw_defaults=[], defaults=[]), body=body, decorator_list=[])
model = ast.ClassDef(name="Reference", bases=[], keywords=[], body=[method], decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[model], type_ignores=[])),
              str(SOURCE), "exec"), scope)

cases = [
    {"name": "weight-scale", "scale": "model.layers.0.attn.weight_scale",
     "weights": ["model.layers.0.attn.weight"]},
    {"name": "scale-inv", "scale": "model.layers.0.attn.weight_scale_inv",
     "weights": ["model.layers.0.attn.weight"]},
    {"name": "qscale-weight", "scale": "model.layers.0.attn.qscale_weight",
     "weights": ["model.layers.0.attn.weight"]},
    {"name": "missing-weight", "scale": "model.layers.0.attn.weight_scale", "weights": []},
    {"name": "unrecognized-scale", "scale": "model.layers.0.attn.scale", "weights": ["model.layers.0.attn.weight"]},
]
rng = random.Random(716390)
suffixes = [".weight_scale", "_scale_inv", ".qscale_weight", ".scale", ".weight_scale.extra"]
for seed in range(512):
    prefix = rng.choice([f"model.layers.{rng.randrange(8)}.attn.q_proj",
                         f"model.layers.{rng.randrange(8)}.mlp.up_proj", f"other.{seed}"])
    suffix = rng.choice(suffixes)
    scale = prefix + suffix
    expected_weight = None
    if suffix == ".weight_scale":
        expected_weight = scale[:-len("_scale")]
    elif suffix == "_scale_inv":
        expected_weight = scale[:-len("_scale_inv")]
    elif suffix == ".qscale_weight":
        expected_weight = scale[:-len("qscale_weight")] + "weight"
    weights = [expected_weight] if expected_weight and rng.randrange(2) else []
    cases.append({"name": f"seed-{seed}", "scale": scale, "weights": weights})

for case in cases:
    instance = scope["Reference"]()
    instance.model_tensors = {name: object() for name in case["weights"]}
    result = instance.run(case["scale"])
    case["expected"] = result
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} FP8 scale-to-weight cases from b13726")
