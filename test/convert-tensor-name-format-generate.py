#!/usr/bin/env python3
"""Execute b13726 ModelBase tensor name format and match helpers."""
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
           for name in ("format_tensor_name", "match_model_tensor_name")]
for method in methods:
    for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
        argument.annotation = None
    method.returns = None
model = ast.ClassDef(name="Reference", bases=[], keywords=[], body=methods, decorator_list=[])
scope = {"gguf": gguf}
exec(compile(ast.fix_missing_locations(ast.Module(body=[model], type_ignores=[])),
              str(SOURCE), "exec"), scope)

cases = []
rng = random.Random(737732)
architectures = list(gguf.MODEL_ARCH.__members__)
suffixes = [".weight", ".bias", ".input_scale", ".lora_a", ".lora_b"]
for seed in range(1024):
    architecture = rng.choice(architectures)
    arch = gguf.MODEL_ARCH[architecture]
    keys = list(gguf.MODEL_TENSORS[arch])
    key = rng.choice(keys)
    template = gguf.TENSOR_NAMES[key]
    bid = rng.randrange(4) if "{bid}" in template else None
    suffix = rng.choice(suffixes)
    instance = scope["Reference"]()
    instance.model_arch = arch
    expected = instance.format_tensor_name(key, bid, suffix)
    wrong_bid = (bid + 1) if bid is not None else 0
    cases.append({"name": f"seed-{seed}", "architecture": architecture,
                  "tensor_type": key.name, "bid": bid, "suffix": suffix,
                  "formatted": expected,
                  "match": instance.match_model_tensor_name(expected, key, bid, suffix),
                  "wrong_bid_match": instance.match_model_tensor_name(expected, key, wrong_bid, suffix)})

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} ModelBase tensor-name format/match cases from b13726")
