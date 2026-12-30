#!/usr/bin/env python3
"""Execute b13726 NomicBertModel.set_gguf_parameters with Bert parent."""
import ast
import copy
import json
import random
import sys
from pathlib import Path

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
nomic = ast.ClassDef(name="ReferenceNomicBertModel",
                     bases=[ast.Name(id="ReferenceBertModel", ctx=ast.Load())], keywords=[],
                     body=[method("NomicBertModel", "set_gguf_parameters")], decorator_list=[])
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=[parent, bert, nomic], type_ignores=[])),
              str(SOURCE), "exec"), scope)

cases = [
    {"name": "dense-model", "is_moe": False, "hparams": {}},
    {"name": "moe-model", "is_moe": True,
     "hparams": {"moe_every_n_layers": 2, "moe_top_k": 4}},
    {"name": "moe-zero-values", "is_moe": True,
     "hparams": {"moe_every_n_layers": 0, "moe_top_k": 0}},
]
for seed in range(64):
    rng = random.Random(seed)
    for trial in range(20):
        is_moe = rng.choice([True, False])
        hparams = {}
        if is_moe:
            hparams["moe_every_n_layers"] = rng.randrange(1, 17)
            hparams["moe_top_k"] = rng.randrange(1, 9)
        cases.append({"name": f"seed-{seed}-{trial}", "is_moe": is_moe,
                      "hparams": hparams})

for case in cases:
    calls = []
    class Writer:
        def __getattr__(self, name):
            return lambda *args: calls.append([name, *args])
    model = scope["ReferenceNomicBertModel"]()
    model.is_moe = case["is_moe"]
    model.hparams = case["hparams"]
    model.cls_out_labels = None
    model.gguf_writer = Writer()
    model._try_set_pooling_type = lambda: None
    model.set_gguf_parameters()
    case["expected_operations"] = calls

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} NomicBERT metadata cases from b13726 source")
