#!/usr/bin/env python3
"""Execute b13726 BailingMoeV3VLModel.set_gguf_parameters."""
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
             if isinstance(node, ast.ClassDef) and node.name == "BailingMoeV3VLModel")
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef) and node.name == "set_gguf_parameters"))
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
parent = ast.ClassDef(name="ReferenceBailingMoeV3Model", bases=[], keywords=[], body=[
    ast.FunctionDef(name="set_gguf_parameters",
                    args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="self")], kwonlyargs=[],
                                       kw_defaults=[], defaults=[]), body=[ast.Pass()], decorator_list=[])
], decorator_list=[])
model = ast.ClassDef(name="ReferenceBailingMoeV3VLModel", bases=[ast.Name(id="ReferenceBailingMoeV3Model", ctx=ast.Load())],
                     keywords=[], body=[method], decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[parent, model], type_ignores=[])),
              str(SOURCE), "exec"), scope)

cases = [
    {"name": "valid-three", "hparams": {"mrope_section": [2, 3, 4], "qk_rope_head_dim": 18}},
    {"name": "valid-short-list", "hparams": {"mrope_section": [4], "qk_rope_head_dim": 8}},
    {"name": "extra-ignored", "hparams": {"mrope_section": [1, 2, 3, 99], "qk_rope_head_dim": 12}},
    {"name": "missing", "hparams": {"qk_rope_head_dim": 16}},
    {"name": "mismatch", "hparams": {"mrope_section": [1, 2, 3], "qk_rope_head_dim": 18}},
]
for seed in range(64):
    rng = random.Random(seed)
    sections = [rng.randrange(0, 17) for _ in range(rng.randrange(0, 7))]
    rope_dim = 2 * sum(sections[:3]) if rng.choice([True, False]) else rng.randrange(0, 129)
    cases.append({"name": f"seed-{seed}", "hparams": {"mrope_section": sections,
                  "qk_rope_head_dim": rope_dim}})

for case in cases:
    calls = []
    class Writer:
        def __getattr__(self, name):
            return lambda *args: calls.append([name, *args])
    instance = scope["ReferenceBailingMoeV3VLModel"]()
    instance.hparams = case["hparams"]
    instance.gguf_writer = Writer()
    try:
        instance.set_gguf_parameters()
        case["expected"] = calls
    except ValueError as error:
        case["expected_error"] = type(error).__name__

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} BailingMoeV3VL rope-section cases from b13726")
