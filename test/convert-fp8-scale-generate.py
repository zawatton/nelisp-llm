#!/usr/bin/env python3
"""Execute b13726 ModelBase._has_fp8_source_scale on weight-name dictionaries."""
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
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef)
                            and node.name == "_has_fp8_source_scale"))
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
model = ast.ClassDef(name="ReferenceModelBase", bases=[], keywords=[], body=[method],
                     decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[model], type_ignores=[])),
              str(SOURCE), "exec"), scope)

cases = []
for name in ("layer.weight", "layer.bias", "weight", "x.weight.extra", "model.layers.2.w.weight"):
    scale_names = [name + "_scale", name + "_scale_inv"]
    scale_names += [name.removesuffix("weight") + "qscale_weight",
                    name.removesuffix(".weight") + ".scale"]
    cases.append({"name": "all-scales-" + name, "weight": name, "tensors": scale_names})
    for idx, scale_name in enumerate(scale_names):
        cases.append({"name": f"scale-{idx}-" + name, "weight": name, "tensors": [scale_name]})
    cases.append({"name": "no-scale-" + name, "weight": name, "tensors": ["other.weight"]})
rng = random.Random(60127)
for seed in range(512):
    name = rng.choice(["model.layers", "visual.encoder", "text_model.blocks", "weight"]) + "." + \
           str(rng.randrange(100)) + rng.choice([".weight", ".bias", ".weight.extra"])
    derived = [name + "_scale", name + "_scale_inv", name.removesuffix("weight") + "qscale_weight",
               name.removesuffix(".weight") + ".scale"]
    tensors = rng.sample(derived + [f"other.{seed}.scale", "random.weight"], rng.randrange(6))
    cases.append({"name": f"seed-{seed}", "weight": name, "tensors": tensors})

for case in cases:
    instance = scope["ReferenceModelBase"]()
    instance.model_tensors = {name: None for name in case["tensors"]}
    case["expected"] = instance._has_fp8_source_scale(case["weight"])
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} FP8 scale-name cases from b13726")
