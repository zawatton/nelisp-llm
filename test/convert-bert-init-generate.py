#!/usr/bin/env python3
"""Execute b13726 BertModel.__init__ classifier-label normalization."""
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
                            and node.name == "__init__"))
method.returns = None
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.body = [node for node in method.body if not (
    isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
    and isinstance(node.value.func, ast.Attribute)
    and node.value.func.attr == "__init__"
    and isinstance(node.value.func.value, ast.Call)
    and isinstance(node.value.func.value.func, ast.Name)
    and node.value.func.value.func.id == "super")]
bert = ast.ClassDef(name="ReferenceBertModel", bases=[], keywords=[],
                    body=[method], decorator_list=[])
module = ast.fix_missing_locations(ast.Module(body=[bert], type_ignores=[]))
scope = {}
exec(compile(module, str(SOURCE), "exec"), scope)
reference_init = scope["ReferenceBertModel"].__init__

def decode(case):
    kind = case["labels_kind"]
    if kind == "none":
        return None
    if kind == "false":
        return False
    if kind == "list":
        return case["labels_value"]
    if kind == "string":
        return case["labels_value"]
    if kind == "mapping":
        return {(entry["key"] if entry["key_type"] == "int" else entry["key"]): entry["value"]
                for entry in case["entries"]}
    raise AssertionError(kind)

def encode(value):
    if value is None:
        return {"expected_kind": "none"}
    if value is False:
        return {"expected_kind": "false"}
    if isinstance(value, dict):
        entries = [{"key_type": "int" if isinstance(key, int) else "str",
                    "key": key, "value": item} for key, item in value.items()]
        return {"expected_kind": "mapping", "expected_entries": entries}
    if isinstance(value, list):
        return {"expected_kind": "list", "expected_value": value}
    if isinstance(value, str):
        return {"expected_kind": "string", "expected_value": value}
    raise AssertionError(type(value))

cases = [
    {"name": "absent", "labels_kind": "none"},
    {"name": "none", "labels_kind": "none"},
    {"name": "empty-map", "labels_kind": "mapping", "entries": []},
    {"name": "false", "labels_kind": "false"},
    {"name": "dummy-map", "labels_kind": "mapping", "entries": [
        {"key_type": "int", "key": 0, "value": "LABEL_0"},
        {"key_type": "int", "key": 1, "value": "LABEL_1"}]},
    {"name": "dummy-map-other-second", "labels_kind": "mapping", "entries": [
        {"key_type": "int", "key": 0, "value": "LABEL_0"},
        {"key_type": "int", "key": 1, "value": "Sentiment"}]},
    {"name": "real-map-two", "labels_kind": "mapping", "entries": [
        {"key_type": "int", "key": 0, "value": "Positive"},
        {"key_type": "int", "key": 1, "value": "Negative"}]},
    {"name": "string-key-map", "labels_kind": "mapping", "entries": [
        {"key_type": "str", "key": "0", "value": "LABEL_0"},
        {"key_type": "str", "key": "1", "value": "LABEL_1"}]},
    {"name": "list-dummy", "labels_kind": "list", "labels_value": ["LABEL_0", "LABEL_1"]},
    {"name": "list-real", "labels_kind": "list", "labels_value": ["Positive", "Negative"]},
    {"name": "string-two", "labels_kind": "string", "labels_value": "xy"},
]

for seed in range(64):
    rng = random.Random(seed)
    for trial in range(24):
        shape = rng.randrange(5)
        case = {"name": f"seed-{seed}-{trial}"}
        if shape == 0:
            case.update(labels_kind="none")
        elif shape == 1:
            case.update(labels_kind="false")
        elif shape == 2:
            case.update(labels_kind="list", labels_value=[
                rng.choice(["LABEL_0", "LABEL_1", "A", "B"]) for _ in range(rng.randrange(0, 5))])
        elif shape == 3:
            case.update(labels_kind="string", labels_value=rng.choice(["", "x", "xy", "LABEL_0"]))
        else:
            size = rng.randrange(0, 5)
            key_style = rng.choice(["int", "str"])
            keys = list(range(size)) if key_style == "int" else [str(i) for i in range(size)]
            case.update(labels_kind="mapping", entries=[
                {"key_type": key_style, "key": key,
                 "value": rng.choice(["LABEL_0", "LABEL_1", "A", "B"])}
                for key in keys])
        cases.append(case)

for case in cases:
    labels = decode(case)
    model = scope["ReferenceBertModel"].__new__(scope["ReferenceBertModel"])
    model.hparams = {} if case["labels_kind"] == "none" else {"id2label": labels}
    try:
        reference_init(model)
        case["expected_error"] = None
        case.update(encode(model.cls_out_labels))
    except Exception as error:
        case["expected_error"] = str(error)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} Bert initializer cases from b13726 source")
