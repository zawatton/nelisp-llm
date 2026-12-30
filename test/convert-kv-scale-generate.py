#!/usr/bin/env python3
"""Execute b13726 ModelBase._prepare_kv_cache_scales on small fake tensors."""
import ast
import copy
import json
import math
import random
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import gguf

SOURCE = Path("/tmp/llama-ref/src/conversion/base.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body if isinstance(node, ast.ClassDef)
             and node.name == "ModelBase")
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef)
                            and node.name == "_prepare_kv_cache_scales"))
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
model = ast.ClassDef(name="Reference", bases=[], keywords=[], body=[method], decorator_list=[])

class Tensor:
    def __init__(self, dtype, values):
        self.dtype = dtype
        self.data = np.asarray(values, dtype=np.float32)

    def __call__(self):
        return self

    def numel(self):
        return self.data.size

    def float(self):
        return self

    def item(self):
        return self.data.item()

    def flatten(self):
        return self

    def numpy(self):
        return self.data

class Writer:
    def __init__(self):
        self.writes = []

    def add_tensor(self, name, value):
        self.writes.append([name, np.asarray(value).reshape(-1).tolist()])

class Lazy:
    @staticmethod
    def to_eager(value):
        return value

scope = {"gguf": gguf, "torch": SimpleNamespace(bfloat16="bfloat16", float32="float32"),
         "LazyTorchTensor": Lazy, "np": np, "math": math,
         "logger": SimpleNamespace(info=lambda *_args, **_kwargs: None)}
exec(compile(ast.fix_missing_locations(ast.Module(body=[model], type_ignores=[])),
              str(SOURCE), "exec"), scope)

cases = [
    {"name": "k-scale-f32", "architecture": "LLAMA", "blocks": 1,
     "tensors": [{"name": "model.layers.0.self_attn.k_proj.k_scale", "dtype": "float32", "values": [0.25]}]},
    {"name": "v-scale-bf16", "architecture": "LLAMA", "blocks": 1,
     "tensors": [{"name": "model.layers.0.self_attn.v_proj.v_scale", "dtype": "bfloat16", "values": [2.0]}]},
    {"name": "fused-qkv-scale", "architecture": "LLAMA", "blocks": 1,
     "tensors": [{"name": "model.layers.0.self_attn.qkv_proj.k_scale", "dtype": "float32", "values": [0.5]}]},
    {"name": "ordered-k-and-v-scales", "architecture": "LLAMA", "blocks": 1,
     "tensors": [{"name": "model.layers.0.self_attn.k_proj.k_scale", "dtype": "float32", "values": [0.25]},
                 {"name": "model.layers.0.self_attn.v_proj.v_scale", "dtype": "float32", "values": [4.0]},
                 {"name": "model.layers.0.mlp.down_proj.k_scale", "dtype": "float32", "values": [1.0]}]},
    {"name": "non-attention-scale-kept", "architecture": "LLAMA", "blocks": 1,
     "tensors": [{"name": "model.layers.0.mlp.down_proj.k_scale", "dtype": "float32", "values": [1.0]}]},
    {"name": "unknown-scale-kept", "architecture": "LLAMA", "blocks": 1,
     "tensors": [{"name": "other.k_scale", "dtype": "float32", "values": [1.0]}]},
    {"name": "zero-error", "architecture": "LLAMA", "blocks": 1,
     "tensors": [{"name": "model.layers.0.self_attn.k_proj.k_scale", "dtype": "float32", "values": [0.0]}]},
    {"name": "dtype-error", "architecture": "LLAMA", "blocks": 1,
     "tensors": [{"name": "model.layers.0.self_attn.k_proj.k_scale", "dtype": "float16", "values": [1.0]}]},
    {"name": "vector-error", "architecture": "LLAMA", "blocks": 1,
     "tensors": [{"name": "model.layers.0.self_attn.v_proj.v_scale", "dtype": "float32", "values": [1.0, 2.0]}]},
]
rng = random.Random(711390)
architectures = ["LLAMA", "QWEN2", "MISTRAL3", "GEMMA3"]
suffixes = ["k_scale", "v_scale"]
for seed in range(512):
    architecture = rng.choice(architectures)
    block = rng.randrange(4)
    tensor_kind = rng.choice(["k_proj", "v_proj", "q_proj", "down_proj", "up_proj", "unknown"])
    if tensor_kind == "unknown":
        name = f"seed.{seed}.attention.{rng.choice(suffixes)}"
    elif tensor_kind.endswith("_proj") and tensor_kind in ("k_proj", "v_proj", "q_proj"):
        name = f"model.layers.{block}.self_attn.{tensor_kind}.{rng.choice(suffixes)}"
    elif tensor_kind in ("down_proj", "up_proj"):
        name = f"model.layers.{block}.mlp.{tensor_kind}.{rng.choice(suffixes)}"
    else:
        name = f"other.{seed}.{rng.choice(suffixes)}"
    if seed % 2:
        value = struct.unpack("<f", struct.pack("<f", rng.choice([0.0, 0.25, 0.5, 1.0, 2.0])))[0]
    else:
        value = rng.choice([0.0, 0.25, 0.5, 1.0, -2.0])
    values = [value] if rng.randrange(6) else [value, 1.0]
    cases.append({"name": f"seed-{seed}", "architecture": architecture, "blocks": 4,
                  "tensors": [{"name": name, "dtype": rng.choice(["float32", "bfloat16", "float16"]),
                               "values": values}]})

for case in cases:
    instance = scope["Reference"]()
    instance.model_tensors = {
        tensor["name"]: Tensor(tensor["dtype"], tensor["values"])
        for tensor in case["tensors"]
    }
    arch = gguf.MODEL_ARCH[case["architecture"]]
    instance.tensor_map = gguf.TensorNameMap(arch, case["blocks"])
    instance.gguf_writer = Writer()
    try:
        instance._prepare_kv_cache_scales()
        case["expected"] = {"remaining": list(instance.model_tensors), "writes": instance.gguf_writer.writes}
    except Exception as error:
        case["expected_error"] = f"{type(error).__name__}: {error}"
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} ModelBase KV-scale cases from b13726")
