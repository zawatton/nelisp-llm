#!/usr/bin/env python3
"""Execute b13726 BloomModel.modify_tensors using NumPy-backed tensor shims."""
import ast
import copy
import json
import random
import re
import sys
import types
from pathlib import Path

import numpy as np

SOURCE = Path("/tmp/llama-ref/src/conversion/bloom.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body
             if isinstance(node, ast.ClassDef) and node.name == "BloomModel")
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef) and node.name == "modify_tensors"))
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
base = ast.ClassDef(name="ReferenceTextModel", bases=[], keywords=[], body=[
    ast.FunctionDef(name="modify_tensors",
                    args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="self"), ast.arg(arg="data_torch"),
                                       ast.arg(arg="name"), ast.arg(arg="bid")],
                                       kwonlyargs=[], kw_defaults=[], defaults=[]),
                    body=[ast.Return(value=ast.Call(func=ast.Name(id="iter", ctx=ast.Load()), args=[
                        ast.List(elts=[ast.Tuple(elts=[ast.Name(id="data_torch", ctx=ast.Load()),
                            ast.Name(id="name", ctx=ast.Load()), ast.Name(id="bid", ctx=ast.Load())],
                            ctx=ast.Load())], ctx=ast.Load())], keywords=[]))], decorator_list=[])],
                    decorator_list=[])
model = ast.ClassDef(name="ReferenceBloomModel", bases=[ast.Name(id="ReferenceTextModel", ctx=ast.Load())],
                     keywords=[], body=[method], decorator_list=[])

class Tensor:
    def __init__(self, values):
        self.array = np.asarray(values)
    def reshape(self, shape):
        return Tensor(self.array.reshape(shape))
    def __getitem__(self, key):
        return Tensor(self.array[key])

torch = types.SimpleNamespace(cat=lambda values, dim=0: Tensor(np.concatenate(
    [value.array for value in values], axis=dim)))
logger = types.SimpleNamespace(info=lambda *_args: None)
scope = {"torch": torch, "re": re, "logger": logger}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base, model], type_ignores=[])),
              str(SOURCE), "exec"), scope)

cases = [
    {"name": "weight-2-head", "n_head": 2, "n_embed": 4, "kind": "weight", "block": 0},
    {"name": "bias-4-head", "n_head": 4, "n_embed": 8, "kind": "bias", "block": 3},
    {"name": "ordinary-prefixed", "n_head": 2, "n_embed": 4, "kind": "ordinary", "block": 1},
    {"name": "regex-suffix", "n_head": 2, "n_embed": 4, "kind": "weight-tail", "block": 2},
    {"name": "missing-head", "n_head": None, "n_embed": 4, "kind": "weight", "block": 0},
    {"name": "missing-embed", "n_head": 2, "n_embed": None, "kind": "bias", "block": 0},
]
for seed in range(64):
    rng = random.Random(seed)
    heads = rng.randrange(1, 9)
    embed = rng.randrange(1, 7) * heads
    cases.append({"name": f"seed-{seed}-{rng.choice(['weight', 'bias', 'ordinary'])}",
                  "n_head": heads, "n_embed": embed,
                  "kind": rng.choice(["weight", "bias", "ordinary"]), "block": rng.randrange(0, 12)})

def plain(value):
    if isinstance(value, Tensor):
        return value.array.tolist()
    return value

for case in cases:
    kind = case["kind"]
    block = case["block"]
    if kind in ("weight", "weight-tail"):
        name = f"transformer.h.{block}.self_attention.query_key_value.weight"
        if kind == "weight-tail":
            name += ".unexpected"
        count = (case["n_head"] * 3 * (case["n_embed"] // case["n_head"]) * case["n_embed"]
                 if case["n_head"] and case["n_embed"] else 0)
    elif kind == "bias":
        name = f"transformer.h.{block}.self_attention.query_key_value.bias"
        count = (case["n_head"] * 3 * (case["n_embed"] // case["n_head"])
                 if case["n_head"] and case["n_embed"] else 0)
    else:
        name = f"transformer.h.{block}.self_attention.dense.weight"
        count = 12
    values = list(range(count))
    instance = scope["ReferenceBloomModel"]()
    instance.hparams = {key: case[value] for key, value in (("n_head", "n_head"), ("hidden_size", "n_embed"))
                        if case[value] is not None}
    instance.map_tensor_name = lambda value: value
    case["source_name"] = name
    case["values"] = values
    try:
        outputs = list(instance.modify_tensors(Tensor(values), name, block))
        case["expected_name"] = outputs[0][1]
        case["expected_data"] = plain(outputs[0][0])
    except AssertionError:
        case["expected_error"] = "AssertionError"

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} Bloom tensor reorder cases from b13726")
