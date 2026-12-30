#!/usr/bin/env python3
"""Execute b13726 BitnetModel vocabulary and GGUF methods."""
import ast
import copy
import json
import sys
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/bitnet.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body
             if isinstance(node, ast.ClassDef) and node.name == "BitnetModel")
methods = [copy.deepcopy(next(node for node in klass.body
                              if isinstance(node, ast.FunctionDef) and node.name == method))
           for method in ("set_vocab", "set_gguf_parameters")]
for method in methods:
    for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
        argument.annotation = None
    method.returns = None
base = ast.ClassDef(name="ReferenceTextModel", bases=[], keywords=[], body=[
    ast.FunctionDef(name="set_gguf_parameters",
                    args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="self")],
                                       kwonlyargs=[], kw_defaults=[], defaults=[]),
                    body=[ast.Pass()], decorator_list=[]),
    ast.FunctionDef(name="_set_vocab_sentencepiece",
                    args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="self")],
                                       kwonlyargs=[], kw_defaults=[], defaults=[]),
                    body=[ast.Expr(value=ast.Call(func=ast.Attribute(
                        value=ast.Attribute(value=ast.Name(id="self", ctx=ast.Load()),
                                            attr="calls", ctx=ast.Load()),
                        attr="append", ctx=ast.Load()),
                        args=[ast.List(elts=[ast.Constant("set_vocab_sentencepiece")],
                                       ctx=ast.Load())], keywords=[]))],
                    decorator_list=[])], decorator_list=[])
model = ast.ClassDef(name="ReferenceBitnetModel", bases=[ast.Name(id="ReferenceTextModel", ctx=ast.Load())],
                     keywords=[], body=methods, decorator_list=[])
sys.path.insert(0, "/tmp/llama-ref/src/gguf-py")
import gguf
scope = {"gguf": gguf}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base, model], type_ignores=[])),
              str(SOURCE), "exec"), scope)

calls = []
class Writer:
    def __getattr__(self, method):
        return lambda *args: calls.append([method, *[
            arg.name if hasattr(arg, "name") else arg for arg in args]])
model = scope["ReferenceBitnetModel"]()
model.calls = calls
model.gguf_writer = Writer()
model.set_vocab()
model.set_gguf_parameters()
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(calls, separators=(",", ":")), encoding="utf-8")
print("generated BitnetModel method calls from b13726")
