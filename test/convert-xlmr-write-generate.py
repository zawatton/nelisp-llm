#!/usr/bin/env python3
"""Execute b13726 XLMRobertaModel.write around adapter writers."""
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
             if isinstance(node, ast.ClassDef) and node.name == "XLMRobertaModel")
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef) and node.name == "write"))
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
base = ast.ClassDef(
    name="ReferenceBase", bases=[], keywords=[],
    body=[ast.FunctionDef(
        name="write", args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="self")],
                                          kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=[ast.Expr(value=ast.Call(
            func=ast.Attribute(value=ast.Attribute(value=ast.Name(id="self", ctx=ast.Load()),
                                                   attr="calls", ctx=ast.Load()),
                               attr="append", ctx=ast.Load()),
            args=[ast.List(elts=[ast.Constant(value="model"),
                                 ast.Constant(value="parent-write")], ctx=ast.Load())],
            keywords=[]))], decorator_list=[])], decorator_list=[])
xlmr = ast.ClassDef(name="ReferenceXLMRobertaModel",
                    bases=[ast.Name(id="ReferenceBase", ctx=ast.Load())], keywords=[],
                    body=[method], decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base, xlmr], type_ignores=[])),
              str(SOURCE), "exec"), scope)

cases = [{"name": "no-adapters", "names": []},
         {"name": "single-adapter", "names": ["retrieval"]},
         {"name": "several-adapters", "names": ["classification", "retrieval", "text-matching"]}]
for seed in range(64):
    rng = random.Random(seed)
    names = [f"adapter-{seed}-{index}" for index in range(rng.randrange(0, 8))]
    rng.shuffle(names)
    cases.append({"name": f"seed-{seed}", "names": names})

for case in cases:
    calls = []
    class Writer:
        def __init__(self, target):
            self.target = target
        def __getattr__(self, method_name):
            return lambda **kwargs: calls.append([self.target, method_name, *kwargs.values()])
    model = scope["ReferenceXLMRobertaModel"]()
    model.calls = calls
    model._lora_files = {name: Writer(name) for name in case["names"]}
    model.write()
    case["expected"] = calls

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} XLM-RoBERTa write cases from b13726")
