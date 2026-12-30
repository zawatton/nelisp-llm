#!/usr/bin/env python3
"""Execute b13726 BailingMoeV3Model.filter_tensors local filtering."""
import ast
import copy
import json
import random
import re
import sys
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/bailingmoe3.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body
             if isinstance(node, ast.ClassDef) and node.name == "BailingMoeV3Model")
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef) and node.name == "filter_tensors"))
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
base = ast.ClassDef(name="ReferenceTextModel", bases=[], keywords=[], body=[
    ast.FunctionDef(name="filter_tensors", args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="cls"),
        ast.arg(arg="item")], kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=[ast.Return(value=ast.Name(id="item", ctx=ast.Load()))], decorator_list=[ast.Name(id="classmethod", ctx=ast.Load())])
], decorator_list=[])
model = ast.ClassDef(name="ReferenceBailingMoeV3Model", bases=[ast.Name(id="ReferenceTextModel", ctx=ast.Load())],
                     keywords=[], body=[method], decorator_list=[])
scope = {"re": re}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base, model], type_ignores=[])),
              str(SOURCE), "exec"), scope)

cases = [
    {"name": "uninitialized", "main": None, "no_mtp": False, "mtp_only": False,
     "tensor": "model.layers.9.attention.weight"},
    {"name": "drop-mtp", "main": 4, "no_mtp": True, "mtp_only": False,
     "tensor": "model.layers.4.mlp.weight"},
    {"name": "mtp-only-keeps-shared", "main": 4, "no_mtp": False, "mtp_only": True,
     "tensor": "model.norm.weight"},
    {"name": "expert-bias-rewrite", "main": 4, "no_mtp": False, "mtp_only": False,
     "tensor": "model.layers.1.mlp.experts.0.expert_bias"},
]
for seed in range(64):
    rng = random.Random(seed)
    main = rng.choice([None, 0, 1, 4, 16])
    layer = rng.randrange(0, 20)
    tensor = rng.choice([f"model.layers.{layer}.attn.weight", f"model.layers.{layer}.expert_bias",
                         "model.word_embeddings.weight", "model.norm.weight", "lm_head.weight",
                         "model.layers.bad.attn.weight", "other.tensor"])
    cases.append({"name": f"seed-{seed}", "main": main, "no_mtp": rng.choice([True, False]),
                  "mtp_only": rng.choice([True, False]), "tensor": tensor})

for case in cases:
    cls = scope["ReferenceBailingMoeV3Model"]
    cls._main_layers = case["main"]
    cls.no_mtp = case["no_mtp"]
    cls.mtp_only = case["mtp_only"]
    result = cls.filter_tensors((case["tensor"], "gen-marker"))
    case["expected"] = None if result is None else result[0]

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} BailingMoeV3 filter cases from b13726")
