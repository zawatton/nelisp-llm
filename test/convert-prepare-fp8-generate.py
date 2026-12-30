#!/usr/bin/env python3
"""Execute the first FP8 validation loop from b13726 ModelBase.prepare_tensors."""
import ast
import copy
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

SOURCE = Path("/tmp/llama-ref/src/conversion/base.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body if isinstance(node, ast.ClassDef)
             and node.name == "ModelBase")
prepare = next(node for node in klass.body if isinstance(node, ast.FunctionDef)
               and node.name == "prepare_tensors")
loop = copy.deepcopy(prepare.body[0])
check = ast.FunctionDef(name="_check_fp8", args=ast.arguments(posonlyargs=[],
    args=[ast.arg(arg="self")], kwonlyargs=[], kw_defaults=[], defaults=[]),
    body=[loop, ast.Return(value=ast.Constant(value=True))], decorator_list=[])
scale = copy.deepcopy(next(node for node in klass.body if isinstance(node, ast.FunctionDef)
                           and node.name == "_has_fp8_source_scale"))
for method in (check, scale):
    for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
        argument.annotation = None
    method.returns = None
model = ast.ClassDef(name="ReferenceModelBase", bases=[], keywords=[],
                     body=[scale, check], decorator_list=[])
scope = {"torch": SimpleNamespace(float8_e4m3fn="float8_e4m3fn", float8_e5m2="float8_e5m2")}
exec(compile(ast.fix_missing_locations(ast.Module(body=[model], type_ignores=[])),
              str(SOURCE), "exec"), scope)

def make(name, dtypes, tensors):
    return {"name": name, "weights": [[n, d] for n, d in dtypes], "tensors": tensors}

cases = [make("fp8-no-scale", [("layer.weight", "float8_e4m3fn")], []),
         make("non-fp8", [("layer.weight", "float16")], []),
         make("non-weight", [("layer.bias", "float8_e4m3fn")], []),
         make("two-weights-first-fails", [("a.weight", "float8_e4m3fn"),
                 ("b.weight", "float8_e5m2")], ["b.weight_scale"])]
for idx, scale_name in enumerate(["layer.weight_scale", "layer.weight_scale_inv",
                                  "layer.qscale_weight", "layer.scale"]):
    cases.append(make(f"fp8-scale-form-{idx}", [("layer.weight", "float8_e5m2")],
                      [scale_name]))
rng = random.Random(289741)
for seed in range(512):
    weights = []
    tensors = []
    for idx in range(rng.randrange(1, 7)):
        name = rng.choice([f"model.layers.{idx}.weight", f"model.layers.{idx}.bias",
                           f"visual.encoder.{idx}.weight", f"weight{idx}"])
        dtype = rng.choice(["float8_e4m3fn", "float8_e5m2", "float16", "bfloat16", "float32"])
        weights.append((name, dtype))
        if rng.randrange(2):
            tensors.append(name + rng.choice(["_scale", "_scale_inv", "qscale_weight", ".scale"]))
    cases.append(make(f"seed-{seed}", weights, tensors))

for case in cases:
    instance = scope["ReferenceModelBase"]()
    instance.model_tensors = {}
    for name, dtype in case["weights"]:
        instance.model_tensors[name] = lambda value=dtype: SimpleNamespace(dtype=value)
    for name in case["tensors"]:
        instance.model_tensors[name] = lambda: SimpleNamespace(dtype="float32")
    try:
        case["expected"] = instance._check_fp8()
    except Exception as error:
        case["expected_error"] = f"{type(error).__name__}: {error}"

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} ModelBase FP8 prepare cases from b13726")
