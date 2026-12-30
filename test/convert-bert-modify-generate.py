#!/usr/bin/env python3
"""Execute b13726 BertModel.modify_tensors name and delegation behavior."""
import ast
import copy
import json
import random
import sys
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/bert.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body
             if isinstance(node, ast.ClassDef) and node.name == "BertModel")
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef)
                            and node.name == "modify_tensors"))
method.returns = None
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
parent = ast.ClassDef(name="ReferenceParent", bases=[], keywords=[], body=[
    ast.FunctionDef(
        name="modify_tensors",
        args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="self"), ast.arg(arg="data"),
                                                  ast.arg(arg="name"), ast.arg(arg="bid")],
                           kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=[ast.Expr(value=ast.Yield(value=ast.Tuple(
            elts=[ast.Name(id="name", ctx=ast.Load()), ast.Name(id="data", ctx=ast.Load())],
            ctx=ast.Load())))], decorator_list=[])
], decorator_list=[])
bert = ast.ClassDef(name="ReferenceBertModel",
                    bases=[ast.Name(id="ReferenceParent", ctx=ast.Load())], keywords=[],
                    body=[method], decorator_list=[])
module = ast.fix_missing_locations(ast.Module(body=[parent, bert], type_ignores=[]))
scope = {}
exec(compile(module, str(SOURCE), "exec"), scope)
reference_method = scope["ReferenceBertModel"].modify_tensors

cases = []
names = ["classifier.weight", "classifier.bias", "classifier.out_proj.weight",
         "model.classifier.weight", "encoder.layer.0.weight", "classifier.gamma"]
label_values = [None, {}, [], {0: "A", 1: "B"}, ["A", "B"], False]
for i, labels in enumerate(label_values):
    for name in names:
        cases.append({"name": f"hand-{i}-{name}", "labels": labels,
                      "tensor_name": name, "data": i})
for seed in range(64):
    rng = random.Random(seed)
    for trial in range(24):
        labels = rng.choice(label_values)
        name = rng.choice(names + [f"classifier.{rng.choice(['weight','bias','other'])}",
                                   f"model.layers.{rng.randrange(4)}.attn.weight"])
        cases.append({"name": f"seed-{seed}-{trial}", "labels": labels,
                      "tensor_name": name, "data": seed * 100 + trial})

for case in cases:
    model = scope["ReferenceBertModel"]()
    model.cls_out_labels = case["labels"]
    outputs = []
    for name, data in (reference_method(model, case["data"], case["tensor_name"], None) or ()):
        outputs.append({"name": name, "data": data})
    case["labels_truthy"] = bool(case["labels"])
    case["expected_outputs"] = outputs

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} BERT modify_tensors cases from b13726 source")
