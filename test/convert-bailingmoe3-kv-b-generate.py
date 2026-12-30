#!/usr/bin/env python3
"""Run b13726 BailingMoeV3Model.modify_tensors kv_b_proj branch."""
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
sys.path.insert(0, "/tmp/llama-ref/src/gguf-py")
import gguf


class Tensor:
    def __init__(self, values):
        self.array = np.asarray(values, dtype=np.float32)

    @property
    def shape(self):
        return self.array.shape

    @property
    def ndim(self):
        return self.array.ndim

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        return Tensor(self.array.reshape(shape))

    view = reshape

    def transpose(self, axis0, axis1):
        return Tensor(self.array.swapaxes(axis0, axis1))


def split(value, sizes, dim):
    indices = np.cumsum(sizes)[:-1]
    return tuple(Tensor(piece) for piece in np.split(value.array, indices, axis=dim))


scope = {"gguf": gguf, "torch": types.SimpleNamespace(split=split)}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base, model], type_ignores=[])),
              str(SOURCE), "exec"), scope)

cases = []
for n_head in (1, 2, 3, 8):
    for v_dim in (1, 2, 4):
        for nope_dim in (1, 2, 5):
            for input_dim in (1, 3):
                cases.append({"name": f"heads-{n_head}-v-{v_dim}-k-{nope_dim}-in-{input_dim}",
                              "heads": n_head, "v": v_dim, "nope": nope_dim,
                              "shape": [n_head * (v_dim + nope_dim), input_dim]})
for seed in range(64):
    rng = random.Random(seed)
    heads, v_dim, nope_dim, input_dim = (rng.randrange(1, 9), rng.randrange(1, 6),
                                          rng.randrange(1, 7), rng.randrange(1, 8))
    rows = heads * (v_dim + nope_dim) + (1 if seed % 4 == 0 else 0)
    cases.append({"name": f"seed-{seed}", "heads": heads, "v": v_dim, "nope": nope_dim,
                  "shape": [rows, input_dim]})

for case in cases:
    count = int(np.prod(case["shape"]))
    data = np.arange(count, dtype=np.float32).reshape(case["shape"]) / np.float32(7.0)
    case["input"] = data.tolist()
    instance = scope["ReferenceBailingMoeV3Model"]()
    instance.hparams = {"num_attention_heads": case["heads"], "v_head_dim": case["v"],
                        "qk_nope_head_dim": case["nope"]}
    instance._experts = None
    instance.is_full_attention = lambda _bid: False
    instance.format_tensor_name = lambda key, bid: gguf.TENSOR_NAMES[key].format(bid=bid) + ".weight"
    try:
        outputs = list(instance.modify_tensors(Tensor(data), "model.layers.2.attention.kv_b_proj.weight", 2))
        case["expected"] = [{"name": name, "data": tensor.array.tolist()} for tensor, name, _bid in outputs]
    except AssertionError as error:
        case["expected_error"] = type(error).__name__

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} BailingMoeV3 kv_b_proj cases from b13726")
