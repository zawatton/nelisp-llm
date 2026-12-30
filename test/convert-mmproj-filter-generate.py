#!/usr/bin/env python3
"""Execute the exact b13726 ModelBase and MmprojModel filter methods."""
import ast
import copy
import json
import random
import sys
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/base.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))

def extract(class_name):
    klass = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                 and node.name == class_name)
    method = copy.deepcopy(next(node for node in klass.body
                                if isinstance(node, ast.FunctionDef)
                                and node.name == "filter_tensors"))
    for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
        argument.annotation = None
    method.returns = None
    return method

base = ast.ClassDef(name="ReferenceModelBase", bases=[], keywords=[],
                    body=[extract("ModelBase")], decorator_list=[])
mmproj = ast.ClassDef(name="ReferenceMmprojModel",
                      bases=[ast.Name(id="ReferenceModelBase", ctx=ast.Load())],
                      keywords=[], body=[extract("MmprojModel")], decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base, mmproj], type_ignores=[])),
              str(SOURCE), "exec"), scope)

names = ["tensor.weight", "model.e_score_correction_bias", "e_score_correction_bias",
         "visual.language_model.layers.0.weight", "model.visual.e_score_correction_bias",
         "visual.e_score_correction_bias", "layer.language_model.weight",
         "model.language_model.layers.0.weight"]
cases = [{"name": name, "input": name} for name in names]
rng = random.Random(920173)
prefixes = ["", "model.", "visual.", "vision.", "audio.", "language_model.", "visual.language_model."]
tails = ["weight", "e_score_correction_bias", "expert.e_score_correction_bias",
         "x.language_model.y", "language_model.e_score_correction_bias"]
for seed in range(512):
    cases.append({"name": f"seed-{seed}", "input": rng.choice(prefixes) + rng.choice(tails)})

for case in cases:
    result = scope["ReferenceMmprojModel"].filter_tensors((case["input"], lambda: None))
    case["expected"] = None if result is None else result[0]
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} Mmproj filter cases from b13726")
