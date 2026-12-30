#!/usr/bin/env python3
"""Execute exact b13726 NeoBert and Bert GGUF parameter methods."""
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

parent = ast.ClassDef(
    name="ReferenceBase", bases=[], keywords=[],
    body=[ast.FunctionDef(name="set_gguf_parameters",
                          args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="self")],
                                             kwonlyargs=[], kw_defaults=[], defaults=[]),
                          body=[ast.Pass()], decorator_list=[])], decorator_list=[])
bert = ast.ClassDef(name="ReferenceBertModel",
                    bases=[ast.Name(id="ReferenceBase", ctx=ast.Load())], keywords=[],
                    body=[method("BertModel", "set_gguf_parameters")], decorator_list=[])
neo = ast.ClassDef(name="ReferenceNeoBert",
                   bases=[ast.Name(id="ReferenceBertModel", ctx=ast.Load())], keywords=[],
                   body=[method("NeoBert", "set_gguf_parameters")], decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[parent, bert, neo], type_ignores=[])),
              str(SOURCE), "exec"), scope)
import gguf
scope["gguf"] = gguf
scope["logger"] = SimpleNamespace(info=lambda _message: None)

cases = [
    {"name": "default-epsilon", "hparams": {"intermediate_size": 768}},
    {"name": "explicit-null-epsilon", "hparams": {"intermediate_size": 769, "norm_eps": None}},
    {"name": "explicit-epsilon", "hparams": {"intermediate_size": 1024, "norm_eps": 1e-5}},
    {"name": "nondivisible", "hparams": {"intermediate_size": 5, "norm_eps": 0}},
]
for seed in range(64):
    rng = random.Random(seed)
    for trial in range(20):
        hparams = {"intermediate_size": rng.randrange(1, 65537)}
        if rng.random() < .65:
            hparams["norm_eps"] = rng.choice([None, 0, 1e-5, 1e-6, 0.0002, -1e-7])
        cases.append({"name": f"seed-{seed}-{trial}", "hparams": hparams})

def normalize(value):
    if hasattr(value, "name") and hasattr(value, "value"):
        return value.name
    if isinstance(value, tuple):
        return list(value)
    return value

for case in cases:
    calls = []
    class Writer:
        def __getattr__(self, name):
            return lambda *args: calls.append([name, *(normalize(arg) for arg in args)])
    model = scope["ReferenceNeoBert"]()
    model.hparams = case["hparams"]
    model.cls_out_labels = None
    model.gguf_writer = Writer()
    model._try_set_pooling_type = lambda: None
    model.set_gguf_parameters()
    case["expected_operations"] = calls

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} NeoBERT metadata cases from b13726 source")
