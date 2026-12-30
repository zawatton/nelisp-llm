#!/usr/bin/env python3
"""Execute b13726 ModernBertModel.modify_tensors through BertModel."""
import ast
import copy
import json
import random
import sys
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/bert.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))

def method(class_name, method_name):
    klass = next(node for node in tree.body
                 if isinstance(node, ast.ClassDef) and node.name == class_name)
    result = copy.deepcopy(next(node for node in klass.body
                                if isinstance(node, ast.FunctionDef)
                                and node.name == method_name))
    for argument in (*result.args.posonlyargs, *result.args.args, *result.args.kwonlyargs):
        argument.annotation = None
    result.returns = None
    return result

base_method = ast.FunctionDef(
    name="modify_tensors",
    args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="self"), ast.arg(arg="data_torch"),
                                              ast.arg(arg="name"), ast.arg(arg="bid")],
                       kwonlyargs=[], kw_defaults=[], defaults=[]),
    body=[ast.Expr(value=ast.Yield(value=ast.Tuple(
        elts=[ast.Name(id="name", ctx=ast.Load()), ast.Name(id="data_torch", ctx=ast.Load())],
        ctx=ast.Load())))], decorator_list=[])
base = ast.ClassDef(name="ReferenceBase", bases=[], keywords=[], body=[base_method],
                    decorator_list=[])
bert = ast.ClassDef(name="ReferenceBertModel",
                    bases=[ast.Name(id="ReferenceBase", ctx=ast.Load())], keywords=[],
                    body=[method("BertModel", "modify_tensors")], decorator_list=[])
modern = ast.ClassDef(name="ReferenceModernBertModel",
                      bases=[ast.Name(id="ReferenceBertModel", ctx=ast.Load())], keywords=[],
                      body=[method("ModernBertModel", "modify_tensors")], decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base, bert, modern], type_ignores=[])),
              str(SOURCE), "exec"), scope)

labels_values = [None, {}, [], {0: "A", 1: "B"}, ["A", "B"], False, "", True]
names = ["classifier.weight", "classifier.bias", "classifier.out_proj.weight",
         "model.classifier.weight", "encoder.layer.0.weight", "classifier.gamma"]
cases = []
for label_index, labels in enumerate(labels_values):
    for name in names:
        cases.append({"name": f"hand-{label_index}-{name}", "labels": labels,
                      "tensor_name": name, "data": label_index})
for seed in range(64):
    rng = random.Random(seed)
    for trial in range(20):
        labels = rng.choice(labels_values)
        name = rng.choice(names + [f"classifier.{rng.choice(['weight', 'bias', 'other'])}",
                                   f"model.layers.{rng.randrange(4)}.attn.weight"])
        cases.append({"name": f"seed-{seed}-{trial}", "labels": labels,
                      "tensor_name": name, "data": seed * 100 + trial})

for case in cases:
    model = scope["ReferenceModernBertModel"]()
    model.cls_out_labels = case["labels"]
    outputs = [[name, data] for name, data in
               model.modify_tensors(case["data"], case["tensor_name"], None)]
    case["expected_outputs"] = outputs
    case["labels_truthy"] = bool(case["labels"])

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} ModernBERT tensor-modification cases from b13726")
