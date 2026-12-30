#!/usr/bin/env python3
"""Execute b13726 BailingMoeV3Model.index_tensors."""
import ast
import copy
import json
import random
import sys
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/bailingmoe3.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "BailingMoeV3Model")
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef) and node.name == "index_tensors"))
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
base = ast.ClassDef(name="ReferenceTextModel", bases=[], keywords=[], body=[
    ast.FunctionDef(name="index_tensors", args=ast.arguments(posonlyargs=[],
        args=[ast.arg(arg="self"), ast.arg(arg="remote_hf_model_id")], kwonlyargs=[],
        kw_defaults=[], defaults=[]), body=[ast.Return(value=ast.Name(id="remote_hf_model_id", ctx=ast.Load()))],
        decorator_list=[])
], decorator_list=[])
model = ast.ClassDef(name="ReferenceBailingMoeV3Model", bases=[ast.Name(id="ReferenceTextModel", ctx=ast.Load())],
                     keywords=[], body=[method], decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base, model], type_ignores=[])),
              str(SOURCE), "exec"), scope)
cases = []
for seed in range(80):
    rng = random.Random(seed)
    remote = rng.choice([None, "owner/model", f"org/model-{seed}"])
    layers = rng.randrange(0, 257)
    instance = scope["ReferenceBailingMoeV3Model"]()
    instance.hparams = {"num_hidden_layers": layers}
    result = instance.index_tensors(remote_hf_model_id=remote)
    cases.append({"name": f"seed-{seed}", "layers": layers, "remote": remote,
                  "expected_main": instance._main_layers, "expected_parent": result})

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} BailingMoeV3 index_tensors cases from b13726")
