#!/usr/bin/env python3
"""Execute b13726 BailingMoeV3VLVisionModel.set_gguf_parameters."""
import ast
import copy
import json
import random
import sys
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/bailingmoe3.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body
             if isinstance(node, ast.ClassDef) and node.name == "BailingMoeV3VLVisionModel")
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef) and node.name == "set_gguf_parameters"))
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
base = ast.ClassDef(name="ReferenceMmprojModel", bases=[], keywords=[], body=[
    ast.FunctionDef(name="set_gguf_parameters",
                    args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="self")], kwonlyargs=[],
                                       kw_defaults=[], defaults=[]), body=[ast.Pass()], decorator_list=[])
], decorator_list=[])
model = ast.ClassDef(name="ReferenceBailingMoeV3VLVisionModel",
                     bases=[ast.Name(id="ReferenceMmprojModel", ctx=ast.Load())],
                     keywords=[], body=[method], decorator_list=[])
sys.path.insert(0, "/tmp/llama-ref/src/gguf-py")
import gguf
scope = {"gguf": gguf}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base, model], type_ignores=[])),
              str(SOURCE), "exec"), scope)
scope["MmprojModel"] = scope["ReferenceMmprojModel"]

cases = [
    {"name": "full-options", "vision": {"disable_merger_proj": True, "out_hidden_size": 1024,
        "spatial_merge_size": 2}, "global": {"text_config": {"rms_norm_eps": 1e-5}}},
    {"name": "defaults", "vision": {"disable_merger_proj": True, "out_hidden_size": 512}, "global": {}},
    {"name": "missing-vision", "vision": None, "global": {}},
]
for seed in range(64):
    rng = random.Random(seed)
    vision = {"disable_merger_proj": True, "out_hidden_size": rng.randrange(1, 4097)}
    if rng.choice([True, False]): vision["spatial_merge_size"] = rng.choice([1, 2, 3, 4, 2.7])
    config = {}
    if rng.choice([True, False]):
        config["text_config"] = {} if rng.choice([True, False]) else {"rms_norm_eps": rng.choice([1e-6, 1e-5, 0.001])}
    cases.append({"name": f"seed-{seed}", "vision": vision, "global": config})

for case in cases:
    calls = []
    class Writer:
        def __getattr__(self, name):
            return lambda *args: calls.append([name, *[
                arg.name if hasattr(arg, "name") else arg for arg in args]])
    instance = scope["ReferenceBailingMoeV3VLVisionModel"]()
    instance.hparams_vision = case["vision"]
    instance.global_config = case["global"]
    instance.gguf_writer = Writer()
    try:
        instance.set_gguf_parameters()
        case["expected"] = calls
    except AssertionError as error:
        case["expected_error"] = type(error).__name__

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} BailingMoeV3 vision GGUF cases from b13726")
