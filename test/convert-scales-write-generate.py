#!/usr/bin/env python3
"""Execute b13726 ModelBase._write_scales_tensor on per-expert scale lists."""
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
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef)
                            and node.name == "_write_scales_tensor"))
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
model = ast.ClassDef(name="Reference", bases=[], keywords=[], body=[method], decorator_list=[])

class Writer:
    def __init__(self):
        self.writes = []

    def add_tensor(self, name, value):
        self.writes.append([name, np.asarray(value).reshape(-1).tolist()])

scope = {"np": np, "logger": SimpleNamespace(info=lambda *_args, **_kwargs: None)}
exec(compile(ast.fix_missing_locations(ast.Module(body=[model], type_ignores=[])),
              str(SOURCE), "exec"), scope)

cases = [
    {"name": "all-one-input", "tensor_name": "layer.input_scale", "values": [1.0, 1.0]},
    {"name": "near-one-input", "tensor_name": "layer.input_scale", "values": [1.000005]},
    {"name": "allclose-edge-input", "tensor_name": "layer.input_scale", "values": [1.000011]},
    {"name": "nontrivial-input", "tensor_name": "layer.input_scale", "values": [1.0, 2.0]},
    {"name": "empty-input", "tensor_name": "layer.input_scale", "values": []},
    {"name": "all-one-weight", "tensor_name": "layer.scale", "values": [1.0]},
]
rng = random.Random(119240)
for seed in range(512):
    values = [rng.choice([1.0, 1.000005, 1.00002, 0.0, 0.5, 2.0, -1.0])
              for _ in range(rng.randrange(7))]
    values = [struct.unpack("<f", struct.pack("<f", value))[0] for value in values]
    name = rng.choice(["blk.0.attn_k.input_scale", "blk.3.attn_v.input_scale",
                       "blk.2.attn_k.scale", "blk.1.attn_up.input_scale"])
    cases.append({"name": f"seed-{seed}", "tensor_name": name, "values": values})

for case in cases:
    case["values"] = [struct.unpack("<f", struct.pack("<f", value))[0]
                      for value in case["values"]]
    instance = scope["Reference"]()
    instance.gguf_writer = Writer()
    instance._write_scales_tensor(case["tensor_name"], case["values"])
    case["expected"] = instance.gguf_writer.writes
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} ModelBase per-expert scale-writer cases from b13726")
