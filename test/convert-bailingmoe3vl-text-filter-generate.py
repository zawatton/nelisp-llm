#!/usr/bin/env python3
"""Execute b13726 BailingMoeV3VLModel text filter and its parent filter."""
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
classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
methods = []
for class_name in ("BailingMoeV3Model", "BailingMoeV3VLModel"):
    method = copy.deepcopy(next(node for node in classes[class_name].body
                                if isinstance(node, ast.FunctionDef) and node.name == "filter_tensors"))
    for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
        argument.annotation = None
    method.returns = None
    methods.append(method)
base = ast.ClassDef(name="ReferenceTextModel", bases=[], keywords=[], body=[
    ast.FunctionDef(name="filter_tensors", args=ast.arguments(posonlyargs=[],
        args=[ast.arg(arg="cls"), ast.arg(arg="item")], kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=[ast.Return(value=ast.Name(id="item", ctx=ast.Load()))],
        decorator_list=[ast.Name(id="classmethod", ctx=ast.Load())])
], decorator_list=[])
parent = ast.ClassDef(name="ReferenceBailingMoeV3Model", bases=[ast.Name(id="ReferenceTextModel", ctx=ast.Load())],
    keywords=[], body=[methods[0]], decorator_list=[])
child = ast.ClassDef(name="ReferenceBailingMoeV3VLModel", bases=[ast.Name(id="ReferenceBailingMoeV3Model", ctx=ast.Load())],
    keywords=[], body=[methods[1]], decorator_list=[])
scope = {"re": re}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base, parent, child], type_ignores=[])),
              str(SOURCE), "exec"), scope)

cases = []
for seed in range(80):
    rng = random.Random(seed)
    main = rng.choice([None, 0, 1, 4, 12, 16])
    layer = rng.randrange(0, 20)
    name = rng.choice([f"linear_proj.{rng.randrange(0, 4)}.{rng.choice(['weight','bias'])}",
                       f"model.layers.{layer}.mlp.experts.0.expert_bias",
                       f"model.layers.{layer}.self_attn.weight", "model.norm.weight",
                       "model.word_embeddings.weight", "lm_head.weight", "other.weight"])
    no_mtp, mtp_only = rng.choice([True, False]), rng.choice([True, False])
    scope["ReferenceBailingMoeV3Model"]._main_layers = main
    scope["ReferenceBailingMoeV3Model"].no_mtp = no_mtp
    scope["ReferenceBailingMoeV3Model"].mtp_only = mtp_only
    result = scope["ReferenceBailingMoeV3VLModel"].filter_tensors((name, lambda: None))
    cases.append({"name": f"seed-{seed}", "tensor": name, "main": main,
                  "no_mtp": no_mtp, "mtp_only": mtp_only,
                  "expected": None if result is None else result[0]})

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} BailingMoeV3VL text-filter cases from b13726")
