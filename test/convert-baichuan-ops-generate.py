#!/usr/bin/env python3
"""Execute b13726 Baichuan vocabulary and metadata methods."""
import ast
import copy
import json
import random
import sys
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/baichuan.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body
             if isinstance(node, ast.ClassDef) and node.name == "BaichuanModel")
methods = [copy.deepcopy(next(node for node in klass.body
                              if isinstance(node, ast.FunctionDef) and node.name == name))
           for name in ("set_vocab", "set_gguf_parameters")]
for method in methods:
    for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
        argument.annotation = None
    method.returns = None
base = ast.ClassDef(name="ReferenceTextModel", bases=[], keywords=[], body=[
    ast.FunctionDef(name="set_gguf_parameters",
                    args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="self")], kwonlyargs=[],
                                       kw_defaults=[], defaults=[]), body=[ast.Pass()],
                    decorator_list=[]),
    ast.FunctionDef(name="_set_vocab_sentencepiece",
                    args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="self")], kwonlyargs=[],
                                       kw_defaults=[], defaults=[]),
                    body=[ast.Expr(value=ast.Call(func=ast.Attribute(value=ast.Name(id="self", ctx=ast.Load()),
                        attr="append", ctx=ast.Load()), args=[ast.Constant("set_vocab_sentencepiece")], keywords=[]))],
                    decorator_list=[])], decorator_list=[])
model = ast.ClassDef(name="ReferenceBaichuanModel", bases=[ast.Name(id="ReferenceTextModel", ctx=ast.Load())],
                     keywords=[], body=methods, decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[base, model], type_ignores=[])),
              str(SOURCE), "exec"), scope)

cases = [{"name": "basic", "hparams": {"hidden_size": 4096, "num_attention_heads": 32}}]
for seed in range(64):
    rng = random.Random(seed)
    heads = rng.randrange(1, 128)
    cases.append({"name": f"seed-{seed}", "hparams": {
        "hidden_size": heads * rng.randrange(1, 257), "num_attention_heads": heads}})

for case in cases:
    calls = []
    class Writer:
        def __getattr__(self, name):
            return lambda *args: calls.append([name, *args])
    model_instance = scope["ReferenceBaichuanModel"]()
    model_instance.append = lambda value: calls.append([value])
    model_instance.hparams = case["hparams"]
    model_instance.gguf_writer = Writer()
    model_instance.set_vocab()
    model_instance.set_gguf_parameters()
    case["expected"] = calls

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} Baichuan metadata cases from b13726")
