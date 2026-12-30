#!/usr/bin/env python3
"""Execute b13726 ModelBase._write_scale_tensor and `_scale_is_trivial'."""
import ast
import copy
import json
import random
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SOURCE = Path("/tmp/llama-ref/src/conversion/base.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body if isinstance(node, ast.ClassDef)
             and node.name == "ModelBase")
methods = [copy.deepcopy(next(node for node in klass.body
                              if isinstance(node, ast.FunctionDef) and node.name == name))
           for name in ("_scale_is_trivial", "_write_scale_tensor")]
for method in methods:
    for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
        argument.annotation = None
    method.returns = None
model = ast.ClassDef(name="Reference", bases=[], keywords=[], body=methods, decorator_list=[])

class Tensor:
    def __init__(self, values):
        self.data = np.asarray(values, dtype=np.float32)

    def numel(self):
        return self.data.size

    def float(self):
        return self

    def sum(self):
        return self.data.sum(dtype=np.float32)

    def numpy(self):
        return self.data

    def flatten(self):
        return self

class Writer:
    def __init__(self):
        self.writes = []

    def add_tensor(self, name, value):
        self.writes.append([name, np.asarray(value).reshape(-1).tolist()])

scope = {"np": np, "logger": SimpleNamespace(info=lambda *_args, **_kwargs: None)}
exec(compile(ast.fix_missing_locations(ast.Module(body=[model], type_ignores=[])),
              str(SOURCE), "exec"), scope)

cases = [
    {"name": "trivial-input-scale", "tensor_name": "layer.input_scale", "values": [1.0]},
    {"name": "trivial-input-scale-empty", "tensor_name": "layer.input_scale", "values": []},
    {"name": "nontrivial-input-scale", "tensor_name": "layer.input_scale", "values": [0.5]},
    {"name": "input-scale-at-threshold", "tensor_name": "layer.input_scale", "values": [1.000002]},
    {"name": "trivial-weight-scale", "tensor_name": "layer.weight_scale", "values": [1.0]},
    {"name": "trivial-multi-element-input", "tensor_name": "layer.input_scale", "values": [1.0, 0.0]},
]
rng = random.Random(82006)
for seed in range(512):
    values = [rng.choice([0.0, 0.25, 0.5, 1.0, 2.0, -1.0])
              for _ in range(rng.randrange(6))]
    if seed % 3 == 0 and len(values) == 1:
        values[0] = 1.0 + rng.choice([-1.5e-6, -5e-7, 5e-7, 1.5e-6])
    values = [struct.unpack("<f", struct.pack("<f", value))[0] for value in values]
    name = rng.choice(["layer.input_scale", "layer.weight_scale", "blk.0.attn_k.input_scale"])
    cases.append({"name": f"seed-{seed}", "tensor_name": name, "values": values})

for case in cases:
    case["values"] = [struct.unpack("<f", struct.pack("<f", value))[0]
                      for value in case["values"]]
    instance = scope["Reference"]()
    instance.gguf_writer = Writer()
    instance._write_scale_tensor(case["tensor_name"], Tensor(case["values"]))
    case["expected"] = instance.gguf_writer.writes
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} ModelBase scale-writer cases from b13726")
