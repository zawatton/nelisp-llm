#!/usr/bin/env python3
"""Execute exact b13726 DistilBERT and BERT GGUF parameter methods."""
import ast
import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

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

parent_method = ast.FunctionDef(
    name="set_gguf_parameters",
    args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="self")],
                       kwonlyargs=[], kw_defaults=[], defaults=[]),
    body=[ast.Pass()], decorator_list=[])
classes = [
    ast.ClassDef(name="ReferenceBase", bases=[], keywords=[], body=[parent_method],
                 decorator_list=[]),
    ast.ClassDef(name="ReferenceBertModel",
                 bases=[ast.Name(id="ReferenceBase", ctx=ast.Load())], keywords=[],
                 body=[method("BertModel", "set_gguf_parameters")], decorator_list=[]),
    ast.ClassDef(name="ReferenceDistilBertModel",
                 bases=[ast.Name(id="ReferenceBertModel", ctx=ast.Load())], keywords=[],
                 body=[method("DistilBertModel", "set_gguf_parameters")], decorator_list=[]),
]
scope = {"logger": SimpleNamespace(info=lambda _message: None)}
exec(compile(ast.fix_missing_locations(ast.Module(body=classes, type_ignores=[])),
              str(SOURCE), "exec"), scope)
reference = scope["ReferenceDistilBertModel"].set_gguf_parameters

cases = [{"name": f"seed-{seed}", "seed": seed} for seed in range(128)]
for case in cases:
    calls = []

    class Writer:
        def __getattr__(self, name):
            return lambda *args: calls.append([name, *args])

    model = scope["ReferenceDistilBertModel"]()
    model.hparams = {}
    model.model_tensors = {}
    model.cls_out_labels = None
    model.gguf_writer = Writer()
    model._try_set_pooling_type = lambda: None
    reference(model)
    case["expected_operations"] = calls

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} DistilBERT metadata cases from b13726 source")
