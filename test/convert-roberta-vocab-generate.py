#!/usr/bin/env python3
"""Execute b13726 RobertaModel.set_vocab with modeled path and writer calls."""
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
             if isinstance(node, ast.ClassDef) and node.name == "RobertaModel")
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef) and node.name == "set_vocab"))
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
parent = ast.ClassDef(
    name="ReferenceParent", bases=[], keywords=[],
    body=[ast.FunctionDef(
        name="set_vocab",
        args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="self")],
                           kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=[ast.Expr(value=ast.Call(func=ast.Attribute(value=ast.Name(id="self", ctx=ast.Load()),
                                                         attr="record_parent", ctx=ast.Load()),
                                      args=[], keywords=[]))], decorator_list=[])],
    decorator_list=[])
model = ast.ClassDef(name="ReferenceRobertaModel",
                     bases=[ast.Name(id="ReferenceParent", ctx=ast.Load())], keywords=[],
                     body=[method], decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[parent, model], type_ignores=[])),
              str(SOURCE), "exec"), scope)
reference = scope["ReferenceRobertaModel"].set_vocab

class FakePath:
    def __init__(self, exists):
        self.file_exists = exists

    def __truediv__(self, _name):
        return self

    def exists(self):
        return self.file_exists

cases = [
    {"name": "json-default-count", "json_exists": True, "hparams": {}},
    {"name": "json-explicit-null", "json_exists": True, "hparams": {"type_vocab_size": None}},
    {"name": "json-zero", "json_exists": True, "hparams": {"type_vocab_size": 0}},
    {"name": "json-false", "json_exists": True, "hparams": {"type_vocab_size": False}},
    {"name": "no-json", "json_exists": False, "hparams": {"type_vocab_size": 2}},
]
for seed in range(64):
    rng = random.Random(seed)
    for trial in range(20):
        hparams = {}
        if rng.random() < .7:
            hparams["type_vocab_size"] = rng.choice([None, 0, 1, 2, 3, False, True, "2"])
        cases.append({"name": f"seed-{seed}-{trial}", "json_exists": rng.choice([True, False]),
                      "hparams": hparams})

for case in cases:
    calls = []
    class Writer:
        def add_token_type_count(self, value):
            calls.append(["add_token_type_count", value])
    instance = scope["ReferenceRobertaModel"]()
    instance.dir_model = FakePath(case["json_exists"])
    instance.hparams = case["hparams"]
    instance.gguf_writer = Writer()
    instance._set_vocab_gpt2 = lambda: calls.append(["set_vocab_gpt2"])
    instance.record_parent = lambda: calls.append(["parent_set_vocab"])
    reference(instance)
    case["expected_operations"] = calls

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} RoBERTa vocab-dispatch cases from b13726 source")
