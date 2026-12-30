#!/usr/bin/env python3
"""Execute b13726 ModelBase._is_nvfp4_compressed_tensors over config shapes."""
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
                            and node.name == "_is_nvfp4_compressed_tensors"))
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
model = ast.ClassDef(name="ReferenceModelBase", bases=[], keywords=[], body=[method],
                     decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[model], type_ignores=[])),
              str(SOURCE), "exec"), scope)

cases = [
    {"name": "other-method", "method": "modelopt", "format": "nvfp4-pack-quantized", "groups": {}},
    {"name": "direct-format", "method": "compressed-tensors", "format": "nvfp4-pack-quantized", "groups": {}},
    {"name": "wrong-format", "method": "compressed-tensors", "format": "int4", "groups": {}},
    {"name": "empty-mixed", "method": "compressed-tensors", "format": "mixed-precision", "groups": {}},
    {"name": "group-match", "method": "compressed-tensors", "format": "mixed-precision",
     "groups": {"g0": {"format": "fp8"}, "g1": {"format": "nvfp4-pack-quantized"}}},
]
rng = random.Random(413977)
for seed in range(512):
    methods = [None, "compressed-tensors", "mxfp4", "modelopt"]
    formats = [None, "mixed-precision", "nvfp4-pack-quantized", "int8"]
    groups = {}
    for idx in range(rng.randrange(5)):
        groups[str(idx)] = rng.choice([None, "fp8", {},
                                       {"format": rng.choice(formats), "other": seed}])
    cases.append({"name": f"seed-{seed}", "method": rng.choice(methods),
                  "format": rng.choice(formats), "groups": groups})

for case in cases:
    case["expected"] = scope["ReferenceModelBase"]._is_nvfp4_compressed_tensors(
        case["method"], case["format"], case["groups"])
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} NVFP4 detection cases from b13726")
