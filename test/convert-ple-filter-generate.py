#!/usr/bin/env python3
"""Execute b13726 ModelBase._include_ple_tensor over name and mode shapes."""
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
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef)
                            and node.name == "_include_ple_tensor"))
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
model = ast.ClassDef(name="Reference", bases=[], keywords=[], body=[method], decorator_list=[])
scope = {"gguf": gguf}
exec(compile(ast.fix_missing_locations(ast.Module(body=[model], type_ignores=[])),
              str(SOURCE), "exec"), scope)

ple_name = gguf.TENSOR_NAMES[gguf.MODEL_TENSOR.PER_LAYER_TOKEN_EMBD] + ".weight"
names = [ple_name, "blk.0.per_layer_token_embd.weight", "model.layers.0.ple.weight",
         "token_embd.weight", "", "arbitrary.per_layer_token_embd"]
cases = []
for name in names:
    for ple_only in (False, True):
        for initial in (False, True):
            cases.append({"name": f"hand-{len(cases)}", "tensor_name": name,
                          "ple_only": ple_only, "has_ple": initial})
rng = random.Random(99184)
for seed in range(512):
    name = rng.choice(names + [f"model.layers.{rng.randrange(10)}.{rng.choice(['weight', 'ple', 'scale'])}"])
    instance = scope["Reference"]()
    instance.ple_only = bool(rng.randrange(2))
    instance._has_ple = bool(rng.randrange(2))
    cases.append({"name": f"seed-{seed}", "tensor_name": name,
                  "ple_only": instance.ple_only, "has_ple": instance._has_ple})

for case in cases:
    instance = scope["Reference"]()
    instance.ple_only = case["ple_only"]
    instance._has_ple = case["has_ple"]
    include = instance._include_ple_tensor(case["tensor_name"])
    case["expected"] = [include, instance._has_ple]
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} ModelBase PLE-filter cases from b13726")
