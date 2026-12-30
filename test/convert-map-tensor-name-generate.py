#!/usr/bin/env python3
"""Execute b13726 ModelBase.map_tensor_name on source tensor-name shapes."""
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
                            and node.name == "map_tensor_name"))
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
model = ast.ClassDef(name="Reference", bases=[], keywords=[], body=[method], decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[model], type_ignores=[])),
              str(SOURCE), "exec"), scope)

names = ["model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.k_proj.bias",
         "model.layers.0.self_attn.v_proj", "model.layers.0.mlp.down_proj.weight",
         "model.embed_tokens.weight", "lm_head.weight", "model.layers.0.self_attn.q_proj.qscale_weight",
         "model.layers.0.self_attn.q_proj.weight_scale", "random.weight", "random.bias", "random"]
architectures = list(gguf.MODEL_ARCH.__members__)
rng = random.Random(224937)
cases = []
maps = {}
for seed in range(1536):
    architecture = rng.choice(architectures)
    block = rng.randrange(4)
    name = rng.choice(names + [f"model.layers.{block}.self_attn.{rng.choice(['q_proj', 'k_proj', 'v_proj', 'o_proj'])}.weight",
                               f"model.layers.{block}.mlp.{rng.choice(['gate_proj', 'up_proj', 'down_proj'])}.weight",
                               f"other.{seed}.weight", f"other.{seed}.bias", f"other.{seed}"])
    instance = scope["Reference"]()
    if architecture not in maps:
        maps[architecture] = gguf.TensorNameMap(gguf.MODEL_ARCH[architecture], 4)
    instance.tensor_map = maps[architecture]
    case = {"name": f"seed-{seed}", "architecture": architecture, "blocks": 4,
            "tensor_name": name}
    try:
        case["expected"] = instance.map_tensor_name(name)
    except Exception as error:
        case["expected_error"] = f"{type(error).__name__}: {error}"
    cases.append(case)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} ModelBase tensor-name map cases from b13726")
