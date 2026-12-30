#!/usr/bin/env python3
"""Execute b13726 ModelBase.tensor_force_quant with its F32 predicate."""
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
           for name in ("match_model_tensor_name", "_tensor_requires_f32", "tensor_force_quant")]
for method in methods:
    for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
        argument.annotation = None
    method.returns = None
model = ast.ClassDef(name="Reference", bases=[], keywords=[], body=methods, decorator_list=[])
scope = {"gguf": gguf}
exec(compile(ast.fix_missing_locations(ast.Module(body=[model], type_ignores=[])),
              str(SOURCE), "exec"), scope)

cases = [
    {"name": "preserved-f32", "architecture": "LLAMA", "name_key": "src.weight",
     "new_name": "blk.0.attn_norm.weight", "bid": 0, "n_dims": 2,
     "preserved": ["src.weight"], "dequantized": [], "as_q8": True},
    {"name": "preserved-f8", "architecture": "LLAMA", "name_key": "src.weight",
     "new_name": "blk.0.attn_q.weight", "bid": 0, "n_dims": 2,
     "preserved": ["src.weight"], "dequantized": [], "as_q8": True},
    {"name": "dequantized-q8", "architecture": "LLAMA", "name_key": "src.weight",
     "new_name": "blk.0.attn_q.weight", "bid": 0, "n_dims": 2,
     "preserved": [], "dequantized": ["src.weight"], "as_q8": True},
    {"name": "q8-disabled", "architecture": "LLAMA", "name_key": "src.weight",
     "new_name": "blk.0.attn_q.weight", "bid": 0, "n_dims": 2,
     "preserved": [], "dequantized": ["src.weight"], "as_q8": False},
    {"name": "one-dimensional", "architecture": "LLAMA", "name_key": "src.weight",
     "new_name": "blk.0.attn_q.weight", "bid": 0, "n_dims": 1,
     "preserved": ["src.weight"], "dequantized": ["src.weight"], "as_q8": True},
]
rng = random.Random(884533)
architectures = list(gguf.MODEL_ARCH.__members__)
for seed in range(1024):
    architecture = rng.choice(architectures)
    block = rng.randrange(4)
    name = rng.choice([f"src.{seed}.weight", f"model.layers.{block}.self_attn.q_proj.weight",
                       f"model.layers.{block}.mlp.up_proj.weight", f"other.{seed}.bias"])
    new_name = rng.choice([f"blk.{block}.attn_q.weight", f"blk.{block}.attn_norm.weight",
                           f"blk.{block}.ffn_up.weight", "token_embd.weight",
                           f"blk.{block}.attn_q.lora_a", f"misc.{seed}.other"])
    cases.append({"name": f"seed-{seed}", "architecture": architecture,
                  "name_key": name, "new_name": new_name, "bid": rng.choice([None, block, block + 1]),
                  "n_dims": rng.randrange(5),
                  "preserved": [name] if rng.randrange(3) == 0 else [],
                  "dequantized": [name] if rng.randrange(2) else [],
                  "as_q8": bool(rng.randrange(2))})

for case in cases:
    instance = scope["Reference"]()
    instance.model_arch = gguf.MODEL_ARCH[case["architecture"]]
    instance._fp8_e4m3_preserved = set(case["preserved"])
    instance._fp8_dequantized = set(case["dequantized"])
    instance._fp8_as_q8 = case["as_q8"]
    result = instance.tensor_force_quant(case["name_key"], case["new_name"],
                                         case["bid"], case["n_dims"])
    case["expected"] = result.name if isinstance(result, gguf.GGMLQuantizationType) else result
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} ModelBase forced-quant cases from b13726")
