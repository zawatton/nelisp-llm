#!/usr/bin/env python3
"""Execute b13726 ModelBase._tag_prec_a4 over global and layer algorithms."""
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
                            and node.name == "_tag_prec_a4"))
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
model = ast.ClassDef(name="Reference", bases=[], keywords=[], body=[method], decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[model], type_ignores=[])),
              str(SOURCE), "exec"), scope)

cases = [
    {"name": "global-w4a16", "hf_name": "model.layers.0.mlp.up_proj.weight",
     "gguf_name": "blk.0.ffn_up.weight", "global": "W4A16_NVFP4", "layers": {}, "prec": {}},
    {"name": "layer-exact-w4a16", "hf_name": "model.layers.0.mlp.up_proj.weight",
     "gguf_name": "blk.0.ffn_up.weight", "global": "NVFP4",
     "layers": {"model.layers.0.mlp.up_proj": "W4A16_NVFP4"}, "prec": {}},
    {"name": "closest-parent-wins", "hf_name": "model.layers.0.mlp.up_proj.bias",
     "gguf_name": "blk.0.ffn_up.bias", "global": "W4A16_NVFP4",
     "layers": {"model.layers.0": "NVFP4", "model.layers.0.mlp.up_proj": "FP8"},
     "prec": {"existing": False}},
    {"name": "parent-w4a16", "hf_name": "model.layers.0.mlp.up_proj.weight",
     "gguf_name": "blk.0.ffn_up.weight", "global": "NVFP4",
     "layers": {"model.layers.0": "W4A16_NVFP4"}, "prec": {}},
    {"name": "global-other", "hf_name": "model.layers.0.mlp.up_proj.weight",
     "gguf_name": "blk.0.ffn_up.weight", "global": "NVFP4", "layers": {}, "prec": {}},
]
rng = random.Random(817790)
algos = [None, "NVFP4", "W4A16_NVFP4", "FP8", "INT8"]
for seed in range(512):
    layer = f"model.layers.{rng.randrange(4)}.mlp.{rng.choice(['up_proj', 'down_proj', 'gate_proj'])}"
    name = layer + rng.choice([".weight", ".bias"])
    layers = {layer: rng.choice(algos)}
    if rng.randrange(2):
        layers[layer.rpartition(".")[0]] = rng.choice(algos)
    prec = {f"old.{seed}": False} if rng.randrange(2) else {}
    cases.append({"name": f"seed-{seed}", "hf_name": name, "gguf_name": f"mapped.{seed}",
                  "global": rng.choice(algos), "layers": layers, "prec": prec})

for case in cases:
    instance = scope["Reference"]()
    instance._nvfp4_global_algo = case["global"]
    instance._nvfp4_layer_algo = case["layers"]
    instance._prec_a4 = copy.deepcopy(case["prec"])
    instance._tag_prec_a4(case["hf_name"], case["gguf_name"])
    case["expected"] = instance._prec_a4
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} ModelBase A4-tag cases from b13726")
