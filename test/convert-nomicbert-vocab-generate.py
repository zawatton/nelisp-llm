#!/usr/bin/env python3
"""Execute b13726 NomicBertModel.set_vocab branch selection."""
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
             if isinstance(node, ast.ClassDef) and node.name == "NomicBertModel")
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
        body=[ast.Return(value=ast.Call(func=ast.Attribute(
            value=ast.Name(id="self", ctx=ast.Load()), attr="record_parent", ctx=ast.Load()),
            args=[], keywords=[]))], decorator_list=[])], decorator_list=[])
model = ast.ClassDef(name="ReferenceNomicBertModel",
                     bases=[ast.Name(id="ReferenceParent", ctx=ast.Load())], keywords=[],
                     body=[method], decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[parent, model], type_ignores=[])),
              str(SOURCE), "exec"), scope)

cases = [{"name": "unigram", "xlmroberta": True},
         {"name": "wordpiece", "xlmroberta": False}]
for seed in range(64):
    rng = random.Random(seed)
    for trial in range(20):
        cases.append({"name": f"seed-{seed}-{trial}",
                      "xlmroberta": rng.choice([True, False])})
for case in cases:
    calls = []
    instance = scope["ReferenceNomicBertModel"]()
    instance._tokenizer_is_xlmroberta = case["xlmroberta"]
    instance._xlmroberta_set_vocab = lambda: calls.append("xlmroberta-set-vocab")
    instance.record_parent = lambda: calls.append("parent-set-vocab")
    instance.set_vocab()
    case["expected_operations"] = calls

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} NomicBERT vocabulary dispatch cases from b13726 source")
