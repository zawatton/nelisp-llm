#!/usr/bin/env python3
"""Execute b13726 decision modify_tensors through the ModernBERT chain."""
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

base = ast.ClassDef(
    name="ReferenceBase", bases=[], keywords=[],
    body=[ast.FunctionDef(
        name="modify_tensors",
        args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="self"), ast.arg(arg="data_torch"),
                                                  ast.arg(arg="name"), ast.arg(arg="bid")],
                           kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=[ast.Expr(value=ast.Yield(value=ast.Tuple(
            elts=[ast.Name(id="name", ctx=ast.Load()), ast.Name(id="data_torch", ctx=ast.Load())],
            ctx=ast.Load())))], decorator_list=[])], decorator_list=[])
bert = ast.ClassDef(name="ReferenceBertModel", bases=[ast.Name(id="ReferenceBase", ctx=ast.Load())],
                    keywords=[], body=[method("BertModel", "modify_tensors")], decorator_list=[])
modern = ast.ClassDef(name="ReferenceModernBertModel",
                      bases=[ast.Name(id="ReferenceBertModel", ctx=ast.Load())], keywords=[],
                      body=[method("ModernBertModel", "modify_tensors")], decorator_list=[])
decision = ast.ClassDef(name="ReferenceDecisionModel",
                        bases=[ast.Name(id="ReferenceModernBertModel", ctx=ast.Load())],
                        keywords=[], body=[method("ModernBertDecisionModel", "modify_tensors")],
                        decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base, bert, modern, decision],
                                                  type_ignores=[])), str(SOURCE), "exec"), scope)

cases = []
fixed = [
    ("head.layers.0.attn.in_proj_weight", 0, 12, 2),
    ("head.layers.4.mlp.in_proj_bias", 4, 12, 2),
    ("head.layers.1.attn.out_proj.weight", 1, 10, 1),
    ("head.layers.0.attn.in_proj_weight", None, 10, 2),
    ("encoder.layers.0.weight", 0, 12, 2),
    ("classifier.weight", 0, 12, 2),
]
for index, (name, bid, block_count, head_layers) in enumerate(fixed):
    cases.append({"name": f"hand-{index}", "tensor_name": name, "bid": bid,
                  "block_count": block_count, "head_layers": head_layers, "data": index})
for seed in range(64):
    rng = random.Random(seed)
    for trial in range(20):
        name = rng.choice([
            f"head.layers.{rng.randrange(0, 8)}.attn.in_proj_weight",
            f"head.layers.{rng.randrange(0, 8)}.mlp.in_proj_bias",
            f"head.layers.{rng.randrange(0, 8)}.mlp.fc{rng.randrange(1, 3)}.weight",
            f"encoder.layers.{rng.randrange(0, 8)}.weight", "classifier.bias"])
        bid = rng.choice([None, 0, 1, 3, 7, 12])
        block_count = rng.randrange(1, 25)
        head_layers = rng.randrange(0, block_count + 1)
        cases.append({"name": f"seed-{seed}-{trial}", "tensor_name": name, "bid": bid,
                      "block_count": block_count, "head_layers": head_layers,
                      "data": seed * 100 + trial})

for case in cases:
    model = scope["ReferenceDecisionModel"]()
    model.block_count = case["block_count"]
    model.hparams = {"decision": {"head_layers": case["head_layers"]}}
    model.cls_out_labels = None
    outputs = [[name, data] for name, data in
               model.modify_tensors(case["data"], case["tensor_name"], case["bid"])]
    case["expected_outputs"] = outputs

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} ModernBERT decision tensor-modification cases from b13726")
