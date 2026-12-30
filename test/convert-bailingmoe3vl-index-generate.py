#!/usr/bin/env python3
"""Execute b13726 BailingMoeV3VLModel.index_tensors config hoisting."""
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
                            if isinstance(node, ast.FunctionDef) and node.name == "index_tensors"))
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
base = ast.ClassDef(name="ReferenceBailingMoeV3Model", bases=[], keywords=[], body=[
    ast.FunctionDef(name="index_tensors", args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="self"),
        ast.arg(arg="remote_hf_model_id")], kwonlyargs=[], kw_defaults=[], defaults=[ast.Constant(None)]),
        body=[ast.Return(value=ast.Tuple(elts=[ast.Constant("parent-index"),
            ast.Name(id="remote_hf_model_id", ctx=ast.Load())], ctx=ast.Load()))], decorator_list=[])
], decorator_list=[])
model = ast.ClassDef(name="ReferenceBailingMoeV3VLModel", bases=[ast.Name(id="ReferenceBailingMoeV3Model", ctx=ast.Load())],
                     keywords=[], body=[method], decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base, model], type_ignores=[])),
              str(SOURCE), "exec"), scope)

cases = [{"name": "no-text-config", "hparams": {"num_hidden_layers": 8}},
         {"name": "merge-overrides", "hparams": {"hidden_size": 1024,
          "text_config": {"hidden_size": 2048, "num_attention_heads": 16}}},
         {"name": "empty-text-config", "hparams": {"text_config": {}}}]
for seed in range(64):
    rng = random.Random(seed)
    hp = {"num_hidden_layers": rng.randrange(1, 128), "hidden_size": rng.randrange(64, 8193),
          "architectures": ["BailingMoeV3VLForConditionalGeneration"]}
    if rng.choice([True, False]):
        hp["text_config"] = {"hidden_size": rng.randrange(64, 8193),
                              "num_attention_heads": rng.randrange(1, 128),
                              "num_hidden_layers": rng.randrange(1, 128)}
    cases.append({"name": f"seed-{seed}", "hparams": hp,
                  "remote": rng.choice([None, "model/repo", "org/model"])})

for case in cases:
    instance = scope["ReferenceBailingMoeV3VLModel"]()
    instance.hparams = case["hparams"]
    returned = instance.index_tensors(case.get("remote"))
    case["expected_hparams"] = instance.hparams
    case["expected_return"] = returned

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} BailingMoeV3VL index cases from b13726")
