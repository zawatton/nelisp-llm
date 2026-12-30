#!/usr/bin/env python3
"""Execute exact b13726 RobertaModel and BertModel initializers."""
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

base_init = ast.FunctionDef(
    name="__init__",
    args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="self"), ast.arg(arg="hparams")],
                       kwonlyargs=[], kw_defaults=[], defaults=[]),
    body=[ast.Assign(targets=[ast.Attribute(value=ast.Name(id="self", ctx=ast.Load()),
                                            attr="hparams", ctx=ast.Store())],
                     value=ast.Name(id="hparams", ctx=ast.Load()))], decorator_list=[])
classes = [
    ast.ClassDef(name="ReferenceBase", bases=[], keywords=[], body=[base_init], decorator_list=[]),
    ast.ClassDef(name="ReferenceBertModel",
                 bases=[ast.Name(id="ReferenceBase", ctx=ast.Load())], keywords=[],
                 body=[method("BertModel", "__init__")], decorator_list=[]),
    ast.ClassDef(name="ReferenceRobertaModel",
                 bases=[ast.Name(id="ReferenceBertModel", ctx=ast.Load())], keywords=[],
                 body=[method("RobertaModel", "__init__")], decorator_list=[]),
]
scope = {}
exec(compile(ast.fix_missing_locations(ast.Module(body=classes, type_ignores=[])),
              str(SOURCE), "exec"), scope)

cases = [
    {"name": "missing-pad", "hparams": {"id2label": None}},
    {"name": "null-pad", "hparams": {"id2label": None, "pad_token_id": None,
                                        "max_position_embeddings": 514}},
    {"name": "pad-zero", "hparams": {"id2label": None, "pad_token_id": 0,
                                        "max_position_embeddings": 514}},
    {"name": "pad-one", "hparams": {"id2label": None, "pad_token_id": 1,
                                       "max_position_embeddings": 514}},
    {"name": "negative-pad", "hparams": {"id2label": None, "pad_token_id": -2,
                                            "max_position_embeddings": 0}},
]
for seed in range(64):
    rng = random.Random(seed)
    for trial in range(20):
        hparams = {"id2label": None}
        if rng.random() < .85:
            hparams["pad_token_id"] = rng.choice([None, *range(-4, 8)])
        if rng.random() < .75:
            hparams["max_position_embeddings"] = rng.randrange(-5, 2050)
        cases.append({"name": f"seed-{seed}-{trial}", "hparams": hparams})

for case in cases:
    hparams = copy.deepcopy(case["hparams"])
    instance = scope["ReferenceRobertaModel"](hparams)
    case["expected_offset"] = instance._position_offset
    case["expected_hparams"] = hparams
    case["expected_vocab_size"] = instance.vocab_size

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} RoBERTa initializer cases from b13726 source")
