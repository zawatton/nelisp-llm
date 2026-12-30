#!/usr/bin/env python3
"""Execute b13726 BailingMoeModel.permute and set_vocab methods."""
import ast
import copy
import json
import random
import sys
from pathlib import Path

import numpy as np

SOURCE = Path("/tmp/llama-ref/src/conversion/bailingmoe.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body
             if isinstance(node, ast.ClassDef) and node.name == "BailingMoeModel")
methods = [copy.deepcopy(next(node for node in klass.body
                              if isinstance(node, ast.FunctionDef) and node.name == name))
           for name in ("set_vocab", "permute")]
for method in methods:
    for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
        argument.annotation = None
    method.returns = None
base = ast.ClassDef(name="ReferenceTextModel", bases=[], keywords=[], body=[
    ast.FunctionDef(name="_set_vocab_gpt2",
                    args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="self")], kwonlyargs=[],
                                       kw_defaults=[], defaults=[]),
                    body=[ast.Expr(value=ast.Call(func=ast.Attribute(
                        value=ast.Attribute(value=ast.Name(id="self", ctx=ast.Load()), attr="calls", ctx=ast.Load()),
                        attr="append", ctx=ast.Load()), args=[ast.Constant("set_vocab_gpt2")], keywords=[]))],
                    decorator_list=[])], decorator_list=[])
model = ast.ClassDef(name="ReferenceBailingMoeModel", bases=[ast.Name(id="ReferenceTextModel", ctx=ast.Load())],
                     keywords=[], body=methods, decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base, model], type_ignores=[])),
              str(SOURCE), "exec"), scope)

class Tensor:
    def __init__(self, values): self.array = np.asarray(values)
    @property
    def shape(self): return self.array.shape
    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], tuple): shape = shape[0]
        return Tensor(self.array.reshape(shape))
    def swapaxes(self, a, b): return Tensor(self.array.swapaxes(a, b))

cases = [{"name": "head-counts-equal", "n_head": 4, "n_head_kv": 4, "shape": [16, 2]},
         {"name": "uses-kv-head-count", "n_head": 8, "n_head_kv": 2, "shape": [8, 3, 2]},
         {"name": "no-kv-head-count", "n_head": 2, "n_head_kv": None, "shape": [8]}]
for seed in range(64):
    rng = random.Random(seed)
    heads = rng.randrange(1, 9)
    kv = rng.choice([None, heads, 1, max(1, heads // 2)])
    effective = kv if kv is not None and kv != heads else heads
    rows = 2 * effective * rng.randrange(1, 4)
    tail = [rng.randrange(1, 4) for _ in range(rng.randrange(0, 3))]
    cases.append({"name": f"seed-{seed}", "n_head": heads, "n_head_kv": kv,
                  "shape": [rows, *tail]})

for case in cases:
    values = np.arange(int(np.prod(case["shape"]))).reshape(case["shape"]).tolist()
    model_instance = scope["ReferenceBailingMoeModel"]()
    calls = []
    model_instance.calls = calls
    model_instance.set_vocab()
    case["vocab_calls"] = calls
    result = model_instance.permute(Tensor(values), case["n_head"], case["n_head_kv"])
    case["weights"] = values
    case["expected"] = result.array.tolist()

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} BailingMoe permutation cases from b13726")
