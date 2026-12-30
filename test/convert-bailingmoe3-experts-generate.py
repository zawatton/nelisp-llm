#!/usr/bin/env python3
"""Execute b13726's BailingMoeV3 expert collection path."""
import ast
import copy
import json
import random
import sys
import types
from pathlib import Path

import numpy as np

SOURCE = Path("/tmp/llama-ref/src/conversion/bailingmoe3.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "BailingMoeV3Model")
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef) and node.name == "modify_tensors"))
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
base = ast.ClassDef(name="ReferenceTextModel", bases=[], keywords=[], body=[
    ast.FunctionDef(name="modify_tensors", args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="self"),
        ast.arg(arg="data_torch"), ast.arg(arg="name"), ast.arg(arg="bid")], kwonlyargs=[],
        kw_defaults=[], defaults=[]), body=[ast.Return(value=ast.Call(func=ast.Name(id="iter", ctx=ast.Load()),
        args=[ast.List(elts=[ast.Tuple(elts=[ast.Name(id="data_torch", ctx=ast.Load()),
            ast.Name(id="name", ctx=ast.Load()), ast.Name(id="bid", ctx=ast.Load())], ctx=ast.Load())],
            ctx=ast.Load())], keywords=[]))], decorator_list=[])
], decorator_list=[])
model = ast.ClassDef(name="ReferenceBailingMoeV3Model", bases=[ast.Name(id="ReferenceTextModel", ctx=ast.Load())],
                     keywords=[], body=[method], decorator_list=[])


class Tensor:
    def __init__(self, values):
        self.array = np.asarray(values, dtype=np.float32)


def stack(values, dim=0):
    return Tensor(np.stack([item.array for item in values], axis=dim))


scope = {"torch": types.SimpleNamespace(stack=stack)}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base, model], type_ignores=[])),
              str(SOURCE), "exec"), scope)
cases = []
for seed in range(64):
    rng = random.Random(seed)
    n_experts = 1 + seed % 7
    shape = [1 + seed % 4, 1 + (seed // 3) % 3]
    entries = [(expert, projection) for expert in range(n_experts)
               for projection in ("down_proj", "gate_proj", "up_proj")]
    rng.shuffle(entries)
    data = []
    for serial, (expert, projection) in enumerate(entries):
        tensor_name = f"model.layers.2.mlp.experts.{expert}.{projection}.weight"
        values = (np.arange(int(np.prod(shape)), dtype=np.float32).reshape(shape) +
                  np.float32(serial / 13.0))
        data.append({"name": tensor_name, "data": values.tolist()})
    instance = scope["ReferenceBailingMoeV3Model"]()
    instance.hparams = {"num_experts": n_experts}
    instance.block_count = 4
    instance._experts = None
    instance.is_full_attention = lambda _bid: False
    instance.format_tensor_name = lambda key, bid: f"blk.{bid}.{key}"
    events = []
    for item in data:
        outputs = list(instance.modify_tensors(Tensor(item["data"]), item["name"], 2))
        events.append([{"name": name, "data": tensor.array.tolist()}
                       for tensor, name, _bid in outputs])
    cases.append({"name": f"seed-{seed}-experts-{n_experts}", "experts": n_experts,
                  "shape": shape, "inputs": data, "expected_events": events})

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} BailingMoeV3 expert-order cases from b13726")
