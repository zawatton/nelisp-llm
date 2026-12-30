#!/usr/bin/env python3
"""Execute b13726 Bienenelfe1Model.set_gguf_parameters."""
import ast
import copy
import json
import random
import sys
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/bienenelfe1.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body
             if isinstance(node, ast.ClassDef) and node.name == "Bienenelfe1Model")
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef)
                            and node.name == "set_gguf_parameters"))
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
base = ast.ClassDef(
    name="ReferenceAfmoeModel", bases=[], keywords=[],
    body=[ast.FunctionDef(
        name="set_gguf_parameters",
        args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="self")],
                           kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=[ast.Pass()], decorator_list=[])], decorator_list=[])
model = ast.ClassDef(name="ReferenceBienenelfe1Model",
                     bases=[ast.Name(id="ReferenceAfmoeModel", ctx=ast.Load())],
                     keywords=[], body=[method], decorator_list=[])
sys.path.insert(0, "/tmp/llama-ref/src/gguf-py")
import gguf
scope = {"gguf": gguf}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base, model], type_ignores=[])),
              str(SOURCE), "exec"), scope)

cases = [{"name": "empty-pattern", "hparams": {"shared_expert_intermediate_size": 0,
                                                    "layer_types": []}},
         {"name": "mixed-pattern", "hparams": {"shared_expert_intermediate_size": 1024,
                                                    "layer_types": ["sliding_attention", "full_attention", "other"]}}]
for seed in range(64):
    rng = random.Random(seed)
    pool = ["sliding_attention", "full_attention", "local", "", None, 0]
    cases.append({"name": f"seed-{seed}",
                  "hparams": {"shared_expert_intermediate_size": rng.choice([0, 1, 64, 1024, [8, 16]]),
                              "layer_types": [rng.choice(pool) for _ in range(rng.randrange(0, 17))]}})

def normalize(value):
    if hasattr(value, "name") and hasattr(value, "value"):
        return value.name
    if isinstance(value, tuple):
        return list(value)
    return value

for case in cases:
    calls = []
    class Writer:
        def __getattr__(self, method_name):
            return lambda *args: calls.append([method_name, *(normalize(arg) for arg in args)])
    model = scope["ReferenceBienenelfe1Model"]()
    model.hparams = case["hparams"]
    model.gguf_writer = Writer()
    model.set_gguf_parameters()
    case["expected"] = calls

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} Bienenelfe1 GGUF parameter cases from b13726")
