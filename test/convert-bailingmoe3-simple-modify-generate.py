#!/usr/bin/env python3
"""Execute ordinary b13726 BailingMoeV3Model.modify_tensors branches."""
import ast
import copy
import json
import random
import re
import sys
import types
from pathlib import Path

import numpy as np

SOURCE = Path("/tmp/llama-ref/src/conversion/bailingmoe3.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body
             if isinstance(node, ast.ClassDef) and node.name == "BailingMoeV3Model")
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
sys.path.insert(0, "/tmp/llama-ref/src/gguf-py")
import gguf

class Tensor:
    def __init__(self, values): self.array = np.asarray(values, dtype=np.float32)
    @property
    def shape(self): return self.array.shape
    @property
    def ndim(self): return self.array.ndim
    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], tuple): shape = shape[0]
        return Tensor(self.array.reshape(shape))

torch = types.SimpleNamespace(exp=lambda value: Tensor(np.exp(value.array)))
scope = {"gguf": gguf, "torch": torch}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base, model], type_ignores=[])),
              str(SOURCE), "exec"), scope)

cases = [
    {"name": "q-conv-2d", "tensor": "x.q_conv1d.weight", "shape": [2, 4], "bid": 0},
    {"name": "k-conv-3d", "tensor": "x.k_conv1d.weight", "shape": [2, 1, 3], "bid": 1},
    {"name": "v-conv-1d-unchanged", "tensor": "x.v_conv1d.weight", "shape": [3], "bid": 2},
    {"name": "A-log", "tensor": "model.layers.1.linear.A_log", "shape": [2, 2], "bid": 1},
    {"name": "dt-bias", "tensor": "model.layers.1.linear.dt_bias", "shape": [3], "bid": 1},
    {"name": "f-proj-nonfull", "tensor": "model.layers.0.attention.f_proj.weight", "shape": [2, 3], "bid": 0, "full": False},
    {"name": "f-proj-full-error", "tensor": "model.layers.1.attention.f_proj.weight", "shape": [2, 3], "bid": 1, "full": True},
    {"name": "g-proj-full", "tensor": "model.layers.1.attention.g_proj.weight", "shape": [2, 3], "bid": 1, "full": True},
    {"name": "g-proj-nonfull", "tensor": "model.layers.0.attention.g_proj.weight", "shape": [2, 3], "bid": 0, "full": False},
]
for seed in range(64):
    rng = random.Random(seed)
    mode = rng.choice(["conv", "log", "bias", "f", "g", "ordinary"])
    if mode == "conv":
        suffix = rng.choice(["q", "k", "v"])
        shape = [rng.randrange(1, 5), rng.randrange(1, 4)] if rng.choice([True, False]) else [rng.randrange(1, 5), 1, rng.randrange(1, 4)]
        name = f"layer.{seed}.{suffix}_conv1d.weight"
    elif mode == "log":
        shape = [rng.randrange(1, 4), rng.randrange(1, 4)]
        name = f"model.layers.{seed}.ssm.A_log"
    elif mode == "bias":
        shape = [rng.randrange(1, 7)]
        name = f"model.layers.{seed}.ssm.dt_bias"
    elif mode in ("f", "g"):
        shape = [rng.randrange(1, 4), rng.randrange(1, 4)]
        name = f"model.layers.{seed}.attention.{mode}_proj.weight"
    else:
        shape = [rng.randrange(1, 5), rng.randrange(1, 4)]
        name = f"model.layers.{seed}.attention.q_proj.weight"
    cases.append({"name": f"seed-{seed}-{mode}", "tensor": name, "shape": shape,
                  "bid": seed, "full": rng.choice([True, False])})

for case in cases:
    if case["tensor"].endswith(".A_log"):
        # The reference backend's vector exp has platform-specific one-ULP
        # results for some inputs; zero is exact on both implementations.
        values = np.zeros(case["shape"], dtype=np.float32).tolist()
    else:
        values = np.linspace(-1.25, 1.5, int(np.prod(case["shape"])), dtype=np.float32).reshape(case["shape"]).tolist()
    case["input_data"] = values
    instance = scope["ReferenceBailingMoeV3Model"]()
    instance.hparams = {}
    instance._experts = None
    instance.is_full_attention = lambda _bid: case.get("full", False)
    instance.format_tensor_name = lambda key, bid: gguf.TENSOR_NAMES[key].format(bid=bid) + ".weight"
    try:
        outputs = list(instance.modify_tensors(Tensor(values), case["tensor"], case["bid"]))
        case["expected_name"] = outputs[0][1]
        case["expected_data"] = outputs[0][0].array.tolist()
    except (AssertionError, ValueError) as error:
        case["expected_error"] = type(error).__name__

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} BailingMoeV3 ordinary tensor cases from b13726")
