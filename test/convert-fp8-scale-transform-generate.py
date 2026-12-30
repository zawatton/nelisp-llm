#!/usr/bin/env python3
"""Execute b13726 ModelBase._transform_fp8_scale with base and override types."""
import ast
import copy
import json
import random
import sys
from pathlib import Path

import gguf

SOURCE = Path("/tmp/llama-ref/src/conversion/base.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body if isinstance(node, ast.ClassDef)
             and node.name == "ModelBase")
methods = [copy.deepcopy(next(node for node in klass.body
                              if isinstance(node, ast.FunctionDef) and node.name == name))
           for name in ("_map_fp8_weight_names", "_transform_fp8_scale")]
for method in methods:
    for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
        argument.annotation = None
    method.returns = None
base_modifier = ast.FunctionDef(name="modify_tensors", args=ast.arguments(posonlyargs=[],
    args=[ast.arg(arg="self"), ast.arg(arg="data"), ast.arg(arg="name"), ast.arg(arg="bid")],
    kwonlyargs=[], kw_defaults=[], defaults=[]), body=[ast.Return(value=ast.Tuple(elts=[], ctx=ast.Load()))],
    decorator_list=[])
base = ast.ClassDef(name="ModelBase", bases=[], keywords=[],
                    body=[base_modifier, *methods], decorator_list=[])
override_method = copy.deepcopy(base_modifier)
override = ast.ClassDef(name="OverrideModel", bases=[ast.Name("ModelBase", ast.Load())],
                        keywords=[], body=[override_method], decorator_list=[])
scope = {"gguf": gguf}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base, override], type_ignores=[])),
              str(SOURCE), "exec"), scope)

architectures = list(gguf.MODEL_ARCH.__members__)
names = ["model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.q_proj",
         "model.layers.0.self_attn.q_proj.bias", "model.layers.0.mlp.up_proj.weight",
         "arbitrary.weight"]
cases = []
for architecture in architectures:
    for name in names:
        for overridden in (False, True):
            cases.append({"name": f"{architecture}:{name}:{overridden}",
                          "architecture": architecture, "blocks": 2,
                          "tensor_name": name, "overridden": overridden})
rng = random.Random(330275)
for seed in range(512):
    architecture = rng.choice(architectures)
    block = rng.randrange(2)
    component = rng.choice(["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "norm"])
    name = rng.choice([f"model.layers.{block}.self_attn.{component}.weight",
                       f"model.layers.{block}.mlp.{component}", f"other.{seed}.weight"])
    cases.append({"name": f"seed-{seed}", "architecture": architecture, "blocks": 2,
                  "tensor_name": name, "overridden": bool(rng.randrange(2))})

for case in cases:
    instance = (scope["OverrideModel"] if case["overridden"] else scope["ModelBase"])()
    instance.tensor_map = gguf.TensorNameMap(gguf.MODEL_ARCH[case["architecture"]], case["blocks"])
    result = instance._transform_fp8_scale(case["tensor_name"], "scale-sentinel")
    case["expected"] = list(result) if result is not None else None
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} FP8 scale-transform cases from b13726")
