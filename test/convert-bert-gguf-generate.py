#!/usr/bin/env python3
"""Execute b13726 BertModel.set_gguf_parameters with a stub base/writer."""
import ast
import copy
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

SOURCE = Path("/tmp/llama-ref/src/conversion/bert.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body
             if isinstance(node, ast.ClassDef) and node.name == "BertModel")
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef)
                            and node.name == "set_gguf_parameters"))
method.returns = None
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.body = [node for node in method.body if not (
    isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
    and isinstance(node.value.func, ast.Attribute)
    and node.value.func.attr == "set_gguf_parameters"
    and isinstance(node.value.func.value, ast.Call)
    and isinstance(node.value.func.value.func, ast.Name)
    and node.value.func.value.func.id == "super")]
parent = ast.ClassDef(name="ReferenceParent", bases=[], keywords=[], body=[
    ast.FunctionDef(name="set_gguf_parameters",
                    args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="self")],
                                       kwonlyargs=[], kw_defaults=[], defaults=[]),
                    body=[ast.Pass()], decorator_list=[])], decorator_list=[])
beam = ast.ClassDef(name="ReferenceBertModel",
                    bases=[ast.Name(id="ReferenceParent", ctx=ast.Load())], keywords=[],
                    body=[method], decorator_list=[])
module = ast.fix_missing_locations(ast.Module(body=[parent, beam], type_ignores=[]))
scope = {}
exec(compile(module, str(SOURCE), "exec"), scope)
reference_method = scope["ReferenceBertModel"].set_gguf_parameters

def cases_for_mapping(name, entries):
    return {"name": name, "labels_kind": "mapping", "entries": entries}

cases = [
    {"name": "no-labels", "labels_kind": "none"},
    {"name": "empty-labels", "labels_kind": "mapping", "entries": []},
    cases_for_mapping("numeric-sort", [
        {"key_type": "int", "key": 10, "value": "ten"},
        {"key_type": "int", "key": 2, "value": "two"}]),
    cases_for_mapping("string-sort", [
        {"key_type": "str", "key": "2", "value": "two"},
        {"key_type": "str", "key": "10", "value": "ten"}]),
    cases_for_mapping("mixed-order", [
        {"key_type": "str", "key": "0", "value": "zero"},
        {"key_type": "int", "key": 1, "value": "one"}]),
]

for seed in range(64):
    rng = random.Random(seed)
    for trial in range(20):
        case = {"name": f"seed-{seed}-{trial}", "pooling_operations": []}
        case["pooling_operations"] = (
            [["add_pooling_type", rng.choice(["MEAN", "CLS", "LAST"])]]
            if rng.random() < 0.35 else [])
        shape = rng.randrange(4)
        if shape == 0:
            case["labels_kind"] = "none"
        elif shape == 1:
            case["labels_kind"] = "mapping"
            case["entries"] = []
        else:
            size = rng.randrange(1, 6)
            key_type = "int" if shape == 2 else "str"
            case["labels_kind"] = "mapping"
            case["entries"] = [
                {"key_type": key_type,
                 "key": index if key_type == "int" else str(index),
                 "value": rng.choice(["LABEL_0", "Positive", "Negative", "Class %d" % index])}
                for index in range(size)]
        cases.append(case)

for case in cases:
    if case["labels_kind"] == "none":
        labels = None
    elif case["labels_kind"] == "mapping":
        labels = {(entry["key"] if entry["key_type"] == "int" else entry["key"]):
                  entry["value"] for entry in case.get("entries", [])}
    calls = []
    class Writer:
        def __getattr__(self, name):
            return lambda *args: calls.append([name, *args])
    def set_pooling(model):
        calls.extend(case.get("pooling_operations", []))
    model = SimpleNamespace(cls_out_labels=labels, gguf_writer=Writer(),
                            _try_set_pooling_type=lambda: None)
    model._try_set_pooling_type = lambda: calls.extend(case.get("pooling_operations", []))
    try:
        reference_method(model)
        case["expected_error"] = None
    except Exception as error:
        case["expected_error"] = str(error)
    case["expected_operations"] = calls

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} BERT metadata cases from b13726 source")
