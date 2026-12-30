#!/usr/bin/env python3
"""Execute the b13726 Qwen3VL, MmprojModel, and ModelBase filter methods."""
import ast
import copy
import json
import random
import sys
from pathlib import Path

CONVERSION = Path("/tmp/llama-ref/src/conversion/qwen3vl.py")
BASE = Path("/tmp/llama-ref/src/conversion/base.py")
OUTPUT = Path(sys.argv[1])

def method_from(path, class_name, method_name):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    klass = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                 and node.name == class_name)
    method = copy.deepcopy(next(node for node in klass.body
                                if isinstance(node, ast.FunctionDef)
                                and node.name == method_name))
    for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
        argument.annotation = None
    method.returns = None
    return method

base_filter = method_from(BASE, "ModelBase", "filter_tensors")
mmproj_filter = method_from(BASE, "MmprojModel", "filter_tensors")
qwen_filter = method_from(CONVERSION, "Qwen3VLVisionModel", "filter_tensors")
base_class = ast.ClassDef(name="ReferenceModelBase", bases=[], keywords=[],
                          body=[base_filter], decorator_list=[])
mmproj_class = ast.ClassDef(name="ReferenceMmprojModel",
                            bases=[ast.Name(id="ReferenceModelBase", ctx=ast.Load())],
                            keywords=[], body=[mmproj_filter], decorator_list=[])
qwen_class = ast.ClassDef(name="ReferenceQwen3VLVisionModel",
                          bases=[ast.Name(id="ReferenceMmprojModel", ctx=ast.Load())],
                          keywords=[], body=[qwen_filter], decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base_class, mmproj_class, qwen_class],
                                                  type_ignores=[])), str(CONVERSION), "exec"), scope)

names = ["lm_head.weight", "lm_head.extra.weight", "mtp.layers.0.weight",
         "mtp_projection.weight", "model.visual.patch_embed.proj.weight",
         "visual.patch_embed.proj.weight", "visual.merger.linear_fc1.weight",
         "model.text.layers.0.weight", "model.visual.language_model.x.weight",
         "visual.language_model.x.weight", "visual.foo.e_score_correction_bias",
         "language_model.visual.x.weight", "model.visual.foo.e_score_correction_bias"]
cases = [{"name": name, "input": name} for name in names]
rng = random.Random(603188)
prefixes = ["", "model.", "model.visual.", "visual.", "model.text.", "lm_head.", "mtp.",
            "language_model.", "visual.language_model."]
tails = ["weight", "bias", "patch_embed.proj.weight", "merger.linear_fc1.weight",
         "e_score_correction_bias", "foo.language_model.bar", "deepstack_merger_list.2.norm.weight"]
for seed in range(512):
    name = rng.choice(prefixes) + rng.choice(["", "visual.", "lm_head.", "mtp.", "block.0."])
    name += rng.choice(tails)
    cases.append({"name": f"seed-{seed}", "input": name})

for case in cases:
    result = scope["ReferenceQwen3VLVisionModel"].filter_tensors((case["input"], lambda: None))
    case["expected"] = None if result is None else result[0]
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} Qwen3VL vision-filter cases from b13726")
