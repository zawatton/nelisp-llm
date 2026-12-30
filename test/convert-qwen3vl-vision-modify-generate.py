#!/usr/bin/env python3
"""Execute b13726 Qwen3VLVisionModel.modify_tensors branches."""
import ast
import copy
import json
import random
import sys
import types
from pathlib import Path

import numpy as np

SOURCE = Path("/tmp/llama-ref/src/conversion/qwen3vl.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body if isinstance(node, ast.ClassDef)
             and node.name == "Qwen3VLVisionModel")
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef) and node.name == "modify_tensors"))
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
base = ast.ClassDef(name="ReferenceMmprojModel", bases=[], keywords=[], body=[
    ast.FunctionDef(name="modify_tensors", args=ast.arguments(posonlyargs=[],
        args=[ast.arg(arg="self"), ast.arg(arg="data_torch"), ast.arg(arg="name"), ast.arg(arg="bid")],
        kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=[ast.Expr(value=ast.Yield(value=ast.Tuple(elts=[ast.Name(id="name", ctx=ast.Load()),
            ast.Name(id="data_torch", ctx=ast.Load())], ctx=ast.Load())))], decorator_list=[])
], decorator_list=[])
model = ast.ClassDef(name="ReferenceQwen3VLVisionModel",
                     bases=[ast.Name(id="ReferenceMmprojModel", ctx=ast.Load())],
                     keywords=[], body=[method], decorator_list=[])
sys.path.insert(0, "/tmp/llama-ref/src/gguf-py")
import gguf


class Tensor:
    def __init__(self, values):
        self.array = np.asarray(values)

    @property
    def shape(self):
        return self.array.shape

    def __getitem__(self, index):
        return Tensor(self.array[index])


scope = {"gguf": gguf}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base, model], type_ignores=[])),
              str(SOURCE), "exec"), scope)

def parent_modify(instance, data, name, _bid):
    mapped = instance.tensor_map.get_name(key=name, try_suffixes=(".weight", ".bias"))
    if mapped is None:
        raise ValueError(f"Can not map tensor {name!r}")
    yield (mapped, data)

scope["ReferenceMmprojModel"].modify_tensors = parent_modify
scope["MmprojModel"] = scope["ReferenceMmprojModel"]
cases = [
    {"name": "deepstack-norm", "tensor": "visual.deepstack_merger_list.0.norm.weight",
     "deepstack": [3, 7, 11], "data": [1, 2]},
    {"name": "deepstack-fc1", "tensor": "visual.deepstack_merger_list.1.linear_fc1.bias",
     "deepstack": [3, 7, 11], "data": [3, 4]},
    {"name": "deepstack-fc2", "tensor": "visual.deepstack_merger_list.2.linear_fc2.weight",
     "deepstack": [3, 7, 11], "data": [5, 6]},
    {"name": "merger-fc1", "tensor": "visual.merger.linear_fc1.weight", "deepstack": [], "data": [1, 2]},
    {"name": "merger-fc2", "tensor": "visual.merger.linear_fc2.bias", "deepstack": [], "data": [3, 4]},
    {"name": "merger-norm", "tensor": "visual.merger.norm.weight", "deepstack": [], "data": [5, 6]},
    {"name": "patch-bias", "tensor": "visual.patch_embed.proj.bias", "deepstack": [], "data": [1, 2]},
    {"name": "patch-weight", "tensor": "visual.patch_embed.proj.weight", "deepstack": [],
     "data": np.arange(2 * 2 * 2 * 2 * 3).reshape(2, 2, 2, 2, 3).tolist()},
    {"name": "patch-temporal-error", "tensor": "visual.patch_embed.proj.weight", "deepstack": [],
     "data": np.arange(2 * 1 * 3 * 1 * 2).reshape(2, 1, 3, 1, 2).tolist()},
    {"name": "parent-alias", "tensor": "visual.blocks.0.attn.q.weight", "deepstack": [], "data": [1, 2]},
    {"name": "parent-unmapped", "tensor": "unmapped.tensor", "deepstack": [], "data": [3, 4]},
    {"name": "unexpected-deepstack", "tensor": "visual.deepstack_merger_list.0.other.weight",
     "deepstack": [3], "data": [1]},
    {"name": "unexpected-merger", "tensor": "visual.merger.unknown.weight", "deepstack": [], "data": [1]},
]
for seed in range(64):
    rng = random.Random(seed)
    deepstack = [rng.randrange(1, 33) for _ in range(rng.randrange(1, 6))]
    index = rng.randrange(len(deepstack))
    target = rng.choice(["norm.weight", "linear_fc1.bias", "linear_fc2.weight"])
    shape = (1 + seed % 3, 2, 2, 1 + seed % 2, 1 + (seed // 2) % 3)
    data = np.arange(int(np.prod(shape))).reshape(shape).tolist()
    cases.append({"name": f"seed-{seed}",
                  "tensor": f"visual.deepstack_merger_list.{index}.{target}",
                  "deepstack": deepstack, "data": data})

def format_name(key, bid=None, suffix=""):
    template = gguf.TENSOR_NAMES[key]
    if "{bid}" in template:
        template = template.format(bid=bid)
    return template + suffix

for case in cases:
    instance = scope["ReferenceQwen3VLVisionModel"]()
    instance.hparams_vision = {"deepstack_visual_indexes": case["deepstack"]}
    instance.tensor_map = gguf.get_tensor_name_map(gguf.MODEL_ARCH.MMPROJ, 128)
    instance.format_tensor_name = format_name
    try:
        outputs = list(instance.modify_tensors(Tensor(case["data"]), case["tensor"], None))
        case["expected"] = [{"name": name, "data": tensor.array.tolist() if isinstance(tensor, Tensor) else tensor}
                            for name, tensor in outputs]
    except (ValueError, IndexError, AssertionError) as error:
        case["expected_error"] = f"{type(error).__name__}: {error}" if str(error) else type(error).__name__

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} Qwen3VL vision-modify cases from b13726")
