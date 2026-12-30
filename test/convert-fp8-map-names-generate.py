#!/usr/bin/env python3
"""Execute b13726 ModelBase._map_fp8_weight_names on varied tensor maps."""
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
                            and node.name == "_map_fp8_weight_names"))
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
model = ast.ClassDef(name="Reference", bases=[], keywords=[], body=[method], decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[model], type_ignores=[])),
              str(SOURCE), "exec"), scope)

names = ["model.layers.0.self_attn.q_proj.weight", "model.layers.1.self_attn.k_proj.weight",
         "model.layers.0.self_attn.o_proj.weight", "model.layers.2.mlp.up_proj.weight",
         "model.embed_tokens.weight", "lm_head.weight", "model.layers.0.self_attn.q_proj.bias",
         "arbitrary.weight", "weight", "model.layers.0.self_attn.q_proj.weight_scale"]
architectures = list(gguf.MODEL_ARCH.__members__)
cases = []
for architecture in architectures:
    for name in names:
        cases.append({"name": f"{architecture}:{name}", "architecture": architecture,
                      "blocks": 4, "tensor_name": name})
rng = random.Random(310994)
for seed in range(512):
    architecture = rng.choice(architectures)
    block = rng.randrange(4)
    module = rng.choice(["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                         "self_attn.o_proj", "mlp.up_proj", "mlp.down_proj", "input_layernorm"])
    name = rng.choice([f"model.layers.{block}.{module}.weight",
                       f"transformer.h.{block}.{module}.weight",
                       f"model.layers.{block}.{module}",
                       f"model.layers.{block}.{module}.bias", f"other.{seed}.weight"])
    cases.append({"name": f"seed-{seed}", "architecture": architecture,
                  "blocks": 4, "tensor_name": name})

for case in cases:
    instance = scope["Reference"]()
    instance.tensor_map = gguf.TensorNameMap(gguf.MODEL_ARCH[case["architecture"]], case["blocks"])
    case["expected"] = instance._map_fp8_weight_names(case["tensor_name"])
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} FP8 mapped-name cases from b13726")
