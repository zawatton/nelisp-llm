#!/usr/bin/env python3
"""Execute b13726 BertModel._xlmroberta_tokenizer_init on config shapes."""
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
klass = next(node for node in tree.body
             if isinstance(node, ast.ClassDef) and node.name == "BertModel")
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef)
                            and node.name == "_xlmroberta_tokenizer_init"))
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
model = ast.ClassDef(name="ReferenceBertModel", bases=[], keywords=[], body=[method],
                     decorator_list=[])
module = ast.fix_missing_locations(ast.Module(body=[model], type_ignores=[]))
scope = {}
exec(compile(module, str(SOURCE), "exec"), scope)
reference_method = scope["ReferenceBertModel"]._xlmroberta_tokenizer_init

cases = [
    {"name": "no-pad", "hparams": {}},
    {"name": "null-pad", "hparams": {"pad_token_id": None,
                                        "max_position_embeddings": 514}},
    {"name": "pad-zero", "hparams": {"pad_token_id": 0,
                                        "max_position_embeddings": 514}},
    {"name": "pad-one", "hparams": {"pad_token_id": 1,
                                       "max_position_embeddings": 514}},
    {"name": "pad-last-id", "hparams": {"pad_token_id": 2,
                                           "max_position_embeddings": 514}},
    {"name": "no-max", "hparams": {"pad_token_id": 1}},
    {"name": "negative-pad", "hparams": {"pad_token_id": -1,
                                            "max_position_embeddings": 0}},
    {"name": "bool-pad", "hparams": {"pad_token_id": True,
                                        "max_position_embeddings": 8}},
]
for seed in range(64):
    rng = random.Random(seed)
    for trial in range(20):
        hparams = {}
        if rng.random() < .83:
            hparams["pad_token_id"] = rng.choice([None, *range(-3, 7), True, False])
        if rng.random() < .77:
            hparams["max_position_embeddings"] = rng.choice([*range(0, 2049), -1])
        cases.append({"name": f"seed-{seed}-{trial}", "hparams": hparams})

for case in cases:
    hparams = copy.deepcopy(case["hparams"])
    instance = SimpleNamespace(hparams=hparams)
    try:
        reference_method(instance)
        case["expected_error"] = None
    except Exception as error:
        case["expected_error"] = str(error)
    case["expected_offset"] = getattr(instance, "_position_offset", None)
    case["expected_hparams"] = hparams

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} XLM-RoBERTa position-offset cases from b13726 source")
