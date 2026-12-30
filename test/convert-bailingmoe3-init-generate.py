#!/usr/bin/env python3
"""Execute b13726 BailingMoeV3Model.__init__ block-count decisions."""
import ast
import copy
import json
import random
import sys
import types
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/bailingmoe3.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body
             if isinstance(node, ast.ClassDef) and node.name == "BailingMoeV3Model")
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef) and node.name == "__init__"))
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
base = ast.ClassDef(name="ReferenceTextModel", bases=[], keywords=[], body=[ast.Pass()], decorator_list=[])
model = ast.ClassDef(name="ReferenceBailingMoeV3Model", bases=[ast.Name(id="ReferenceTextModel", ctx=ast.Load())],
                     keywords=[], body=[method], decorator_list=[])
scope = {"gguf": types.SimpleNamespace(MODEL_ARCH=types.SimpleNamespace(BAILINGMOE3="BAILINGMOE3"))}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base, model], type_ignores=[])),
              str(SOURCE), "exec"), scope)

cases = [{"name": "default-nextn", "layers": 8, "nextn": None, "no_mtp": False},
         {"name": "disable-mtp", "layers": 8, "nextn": 4, "no_mtp": True},
         {"name": "include-nextn", "layers": 8, "nextn": 3, "no_mtp": False},
         {"name": "zero-nextn", "layers": 8, "nextn": 0, "no_mtp": False}]
for seed in range(64):
    rng = random.Random(seed)
    cases.append({"name": f"seed-{seed}", "layers": rng.randrange(0, 257),
                  "nextn": rng.choice([None, 0, 1, 2, 8, -1]), "no_mtp": rng.choice([True, False])})

for case in cases:
    model_map_calls = []
    scope["gguf"].get_tensor_name_map = lambda arch, count: (model_map_calls.append([arch, count]) or [arch, count])
    cls = scope["ReferenceBailingMoeV3Model"]
    instance = object.__new__(cls)
    instance.hparams = {"num_hidden_layers": case["layers"]}
    if case["nextn"] is not None:
        instance.hparams["num_nextn_predict_layers"] = case["nextn"]
    instance.no_mtp = case["no_mtp"]
    instance.model_arch = "BAILINGMOE3"
    instance.__init__()
    case["expected"] = instance.block_count
    case["map_calls"] = model_map_calls

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} BailingMoeV3 init cases from b13726")
