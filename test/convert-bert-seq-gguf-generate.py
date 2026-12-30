#!/usr/bin/env python3
"""Execute exact b13726 classifier and BertModel GGUF parameter methods."""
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

def source_method(class_name, method_name):
    klass = next(node for node in tree.body
                 if isinstance(node, ast.ClassDef) and node.name == class_name)
    result = copy.deepcopy(next(node for node in klass.body
                                if isinstance(node, ast.FunctionDef)
                                and node.name == method_name))
    for argument in (*result.args.posonlyargs, *result.args.args, *result.args.kwonlyargs):
        argument.annotation = None
    result.returns = None
    return result

def parent_method():
    return ast.FunctionDef(
        name="set_gguf_parameters",
        args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="self")],
                           kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=[ast.Pass()], decorator_list=[])

base = ast.ClassDef(name="ReferenceBase", bases=[], keywords=[],
                    body=[parent_method()], decorator_list=[])
bert = ast.ClassDef(name="ReferenceBertModel",
                    bases=[ast.Name(id="ReferenceBase", ctx=ast.Load())], keywords=[],
                    body=[source_method("BertModel", "set_gguf_parameters")],
                    decorator_list=[])
classifier = ast.ClassDef(
    name="ReferenceClassifier",
    bases=[ast.Name(id="ReferenceBertModel", ctx=ast.Load())], keywords=[],
    body=[source_method("BertForSequenceClassification", "set_gguf_parameters")],
    decorator_list=[])
module = ast.fix_missing_locations(ast.Module(body=[base, bert, classifier], type_ignores=[]))
scope = {"gguf": SimpleNamespace()}
exec(compile(module, str(SOURCE), "exec"), scope)
reference = scope["ReferenceClassifier"].set_gguf_parameters

cases = [
    {"name": "dense-present-no-activation", "tensor_names": ["classifier.dense.weight"], "hparams": {}},
    {"name": "dense-present-explicit-null", "tensor_names": ["classifier.dense.weight"],
     "hparams": {"classifier_activation": None}},
    {"name": "dense-present-explicit-value", "tensor_names": ["classifier.dense.weight"],
     "hparams": {"classifier_activation": "gelu"}},
    {"name": "dense-absent", "tensor_names": ["classifier.dense.bias"], "hparams": {}},
    {"name": "empty", "tensor_names": [], "hparams": {}},
]
for seed in range(64):
    rng = random.Random(seed)
    for trial in range(20):
        names = [rng.choice(["classifier.dense.weight", "classifier.dense.bias",
                             "pooler.dense.weight", "encoder.weight"])
                 for _ in range(rng.randrange(0, 6))]
        hparams = {}
        if rng.random() < .5:
            hparams["classifier_activation"] = rng.choice([None, "tanh", "relu", "gelu", 0, False])
        cases.append({"name": f"seed-{seed}-{trial}", "tensor_names": names,
                      "hparams": hparams})

for case in cases:
    hparams = copy.deepcopy(case["hparams"])
    calls = []

    class Writer:
        def __getattr__(self, name):
            return lambda *args: calls.append([name, *args])

    instance = scope["ReferenceClassifier"]()
    instance.hparams = hparams
    instance.model_tensors = {name: None for name in case["tensor_names"]}
    instance.cls_out_labels = None
    instance.gguf_writer = Writer()
    instance._try_set_pooling_type = lambda: None
    reference(instance)
    case["expected_hparams"] = hparams
    case["expected_operations"] = calls

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} BERT classifier metadata cases from b13726 source")
