#!/usr/bin/env python3
"""Execute the opening config block of b13726 FP8 tensor preparation."""
import ast
import copy
import json
import random
import sys
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/base.py")
OUTPUT = Path(sys.argv[1])
source_text = SOURCE.read_text(encoding="utf-8")
tree = ast.parse(source_text, filename=str(SOURCE))
klass = next(node for node in tree.body if isinstance(node, ast.ClassDef)
             and node.name == "ModelBase")
prepare = next(node for node in klass.body if isinstance(node, ast.FunctionDef)
               and node.name == "_prepare_fp8_e4m3_tensors")
start = prepare.body[0].lineno
end = next(node.lineno for node in prepare.body
           if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == "scale_tensors")
body = [copy.deepcopy(node) for node in prepare.body if start <= node.lineno < end]
ret = ast.Return(value=ast.List(elts=[ast.Name("quant_config", ast.Load()),
                                      ast.Name("fp8_configs", ast.Load()),
                                      ast.Name("unsupported_layout", ast.Load())], ctx=ast.Load()))
method = ast.FunctionDef(name="run", args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="self")],
    kwonlyargs=[], kw_defaults=[], defaults=[]), body=body + [ret], decorator_list=[])
model = ast.ClassDef(name="Reference", bases=[], keywords=[], body=[method], decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[model], type_ignores=[])),
              str(SOURCE), "exec"), scope)

cases = [
    {"name": "preserve-disabled", "preserve": False, "hparams": {}},
    {"name": "empty-config", "preserve": True, "hparams": {}},
    {"name": "weight-block-null", "preserve": True,
     "hparams": {"quantization_config": {"weight_block_size": None}}},
    {"name": "weight-block-present", "preserve": True,
     "hparams": {"quantization_config": {"weight_block_size": [128, 128]}}},
    {"name": "fp8-tensor", "preserve": True,
     "hparams": {"quantization_config": {"config_groups": {"g": {"weights": {
         "type": "float", "num_bits": 8, "strategy": "tensor"}}}}}},
    {"name": "fp8-channel", "preserve": True,
     "hparams": {"quantization_config": {"config_groups": {"g": {"weights": {
         "type": "float", "num_bits": 8, "strategy": "channel"}}}}}},
    {"name": "fp8-block", "preserve": True,
     "hparams": {"quantization_config": {"config_groups": {"g": {"weights": {
         "type": "float", "num_bits": 8, "strategy": "block"}}}}}},
    {"name": "non-fp8-group", "preserve": True,
     "hparams": {"quantization_config": {"config_groups": {"g": {"weights": {
         "type": "int", "num_bits": 4, "strategy": "block"}}}}}},
]
rng = random.Random(498337)
for seed in range(512):
    groups = {}
    for idx in range(rng.randrange(5)):
        weights = {"type": rng.choice(["float", "int", "float"]),
                   "num_bits": rng.choice([4, 8, 8, 16])}
        for key, value in (("strategy", rng.choice([None, "tensor", "channel", "block"])),
                           ("block_structure", rng.choice([None, None, [1, 128]])),
                           ("group_size", rng.choice([None, None, 32]))):
            if rng.randrange(2):
                weights[key] = value
        groups[f"g{idx}"] = {"weights": weights}
    quant = {"config_groups": groups}
    if rng.randrange(3) == 0:
        quant["weight_block_size"] = rng.choice([None, [64, 64]])
    cases.append({"name": f"seed-{seed}", "preserve": bool(rng.randrange(2)),
                  "hparams": {"quantization_config": quant}})

for case in cases:
    instance = scope["Reference"]()
    instance._preserve_fp8 = case["preserve"]
    instance.hparams = case["hparams"]
    result = instance.run()
    case["expected"] = result
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} FP8 quantization-layout cases from b13726")
