#!/usr/bin/env python3
"""Execute b13726 BailingMoeV3Model.set_vocab."""
import ast
import copy
import json
import sys
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/bailingmoe3.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "BailingMoeV3Model")
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef) and node.name == "set_vocab"))
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
base = ast.ClassDef(name="ReferenceTextModel", bases=[], keywords=[], body=[
    ast.FunctionDef(name="_set_vocab_gpt2", args=ast.arguments(posonlyargs=[],
        args=[ast.arg(arg="self")], kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=[ast.Expr(value=ast.Call(func=ast.Attribute(value=ast.Attribute(value=ast.Name(id="self", ctx=ast.Load()),
            attr="calls", ctx=ast.Load()), attr="append", ctx=ast.Load()),
            args=[ast.Constant(value="gpt2")], keywords=[]))], decorator_list=[])
], decorator_list=[])
model = ast.ClassDef(name="ReferenceBailingMoeV3Model", bases=[ast.Name(id="ReferenceTextModel", ctx=ast.Load())],
                     keywords=[], body=[method], decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base, model], type_ignores=[])),
              str(SOURCE), "exec"), scope)
cases = []
for seed in range(32):
    instance = scope["ReferenceBailingMoeV3Model"]()
    instance.calls = []
    result = instance.set_vocab()
    cases.append({"name": f"seed-{seed}", "calls": instance.calls, "returns_none": result is None})
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} BailingMoeV3 set_vocab cases from b13726")
