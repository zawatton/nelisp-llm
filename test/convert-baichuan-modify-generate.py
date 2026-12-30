#!/usr/bin/env python3
"""Execute b13726 BaichuanModel.modify_tensors on packed W_pack weights."""
import ast
import copy
import json
import random
import sys
import types
from pathlib import Path

import numpy as np

SOURCE = Path("/tmp/llama-ref/src/conversion/baichuan.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body
             if isinstance(node, ast.ClassDef) and node.name == "BaichuanModel")
names = ("modify_tensors", "_reverse_hf_permute", "_reverse_hf_permute_part", "_reverse_hf_part")
methods = [copy.deepcopy(next(node for node in klass.body
                              if isinstance(node, ast.FunctionDef) and node.name == name))
           for name in names]
for method in methods:
    for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
        argument.annotation = None
    method.returns = None
base = ast.ClassDef(name="ReferenceTextModel", bases=[], keywords=[], body=[ast.Pass()], decorator_list=[])
model = ast.ClassDef(name="ReferenceBaichuanModel", bases=[ast.Name(id="ReferenceTextModel", ctx=ast.Load())],
                     keywords=[], body=methods, decorator_list=[])
sys.path.insert(0, "/tmp/llama-ref/src/gguf-py")
import gguf

class Tensor:
    def __init__(self, values):
        self.array = np.asarray(values)
    @property
    def shape(self):
        return self.array.shape
    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        return Tensor(self.array.reshape(shape))
    def swapaxes(self, axis1, axis2):
        return Tensor(self.array.swapaxes(axis1, axis2))
    def __getitem__(self, key):
        return Tensor(self.array[key])

scope = {"gguf": gguf, "logger": types.SimpleNamespace(info=lambda *_args: None)}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base, model], type_ignores=[])),
              str(SOURCE), "exec"), scope)
cases = [{"name": "non-pack-source-recursion", "block": 0, "name_in": "model.layers.0.self_attn.q_proj.weight",
          "heads": 2, "heads_kv": 2, "embed": 4, "non_pack": True}]
for seed in range(64):
    rng = random.Random(seed)
    heads = rng.randrange(1, 9)
    kv_heads = rng.choice([1, heads])
    embed = 2 * heads * rng.randrange(1, 4)
    cases.append({"name": f"seed-{seed}", "block": rng.randrange(0, 16),
                  "name_in": f"model.layers.{rng.randrange(0, 16)}.self_attn.W_pack.weight",
                  "heads": heads, "heads_kv": kv_heads, "embed": embed})

for case in cases:
    bid = case["block"]
    name = case["name_in"] if case.get("non_pack") else f"model.layers.{bid}.self_attn.W_pack.weight"
    hp = {"num_attention_heads": case["heads"], "num_key_value_heads": case["heads_kv"]}
    count = 12 if case.get("non_pack") else 3 * case["embed"] * case["embed"]
    case["source_name"] = name
    case["values"] = list(range(count))
    instance = scope["ReferenceBaichuanModel"]()
    instance.hparams = hp
    instance.map_tensor_name = lambda value: value
    instance.format_tensor_name = lambda key, layer: gguf.TENSOR_NAMES[key].format(bid=layer) + ".weight"
    try:
        output = list(instance.modify_tensors(Tensor(list(range(count))), name, bid))
        case["expected"] = [[tensor_name, tensor.array.tolist()] for tensor_name, tensor in output]
    except Exception as error:
        case["expected_error"] = type(error).__name__

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} Baichuan packed-QKV cases from b13726")
