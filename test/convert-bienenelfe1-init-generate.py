#!/usr/bin/env python3
"""Execute b13726 Bienenelfe1Model.__init__ hparam remapping."""
import ast
import copy
import json
import random
import sys
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/bienenelfe1.py")
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body
             if isinstance(node, ast.ClassDef) and node.name == "Bienenelfe1Model")
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef) and node.name == "__init__"))
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
base = ast.ClassDef(
    name="ReferenceAfmoeModel", bases=[], keywords=[],
    body=[ast.FunctionDef(
        name="__init__",
        args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="self")],
                           vararg=ast.arg(arg="args"), kwonlyargs=[], kw_defaults=[],
                           kwarg=ast.arg(arg="kwargs"), defaults=[]),
        body=[ast.Assign(
            targets=[ast.Attribute(value=ast.Name(id="self", ctx=ast.Load()),
                                   attr="hparams", ctx=ast.Store())],
            value=ast.Subscript(value=ast.Name(id="kwargs", ctx=ast.Load()),
                                slice=ast.Constant(value="hparams"), ctx=ast.Load()))],
        decorator_list=[])], decorator_list=[])
model = ast.ClassDef(name="ReferenceBienenelfe1Model",
                     bases=[ast.Name(id="ReferenceAfmoeModel", ctx=ast.Load())],
                     keywords=[], body=[method], decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base, model], type_ignores=[])),
              str(SOURCE), "exec"), scope)

cases = [{"name": "minimal", "hparams": {"norm_topk_prob": True, "moe_intermediate_size": 128}},
         {"name": "zero-values", "hparams": {"norm_topk_prob": False, "moe_intermediate_size": 0,
                                                  "num_shared_experts": 7,
                                                  "intermediate_size": 12, "route_norm": "old"}}]
for seed in range(64):
    rng = random.Random(seed)
    hparams = {"norm_topk_prob": rng.choice([True, False, 0, 1, "norm"]),
               "moe_intermediate_size": rng.choice([0, 1, 4, 128, 1024, [8, 16], "32"]),
               "extra": rng.choice([None, seed, f"value-{seed}"])}
    if rng.random() < .5:
        hparams["num_shared_experts"] = rng.randrange(2, 16)
    cases.append({"name": f"seed-{seed}", "hparams": hparams})

for case in cases:
    model = object.__new__(scope["ReferenceBienenelfe1Model"])
    model.__init__(hparams=case["hparams"])
    case["expected"] = model.hparams

OUTPUT = Path(sys.argv[1])
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} Bienenelfe1 init cases from b13726")
