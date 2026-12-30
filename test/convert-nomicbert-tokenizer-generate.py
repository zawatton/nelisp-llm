#!/usr/bin/env python3
"""Execute b13726 NomicBertModel._is_tokenizer_xlmroberta on JSON objects."""
import ast
import copy
import json
import random
import sys
import tempfile
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/bert.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body
             if isinstance(node, ast.ClassDef) and node.name == "NomicBertModel")
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef)
                            and node.name == "_is_tokenizer_xlmroberta"))
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
reference_class = ast.ClassDef(name="ReferenceNomicBertModel", bases=[], keywords=[],
                               body=[method], decorator_list=[])
scope = {"json": json}
exec(compile(ast.fix_missing_locations(ast.Module(body=[reference_class], type_ignores=[])),
              str(SOURCE), "exec"), scope)

cases = [
    {"name": "unigram", "tokenizer_json": {"model": {"type": "Unigram"}}},
    {"name": "wordpiece", "tokenizer_json": {"model": {"type": "WordPiece"}}},
    {"name": "bpe-unsupported", "tokenizer_json": {"model": {"type": "BPE"}}},
    {"name": "missing-model", "tokenizer_json": {}},
    {"name": "missing-type", "tokenizer_json": {"model": {}}},
    {"name": "null-model", "tokenizer_json": {"model": None}},
    {"name": "null-type", "tokenizer_json": {"model": {"type": None}}},
]
for seed in range(64):
    rng = random.Random(seed)
    for trial in range(20):
        choice = rng.randrange(6)
        if choice == 0:
            tokenizer_json = {}
        elif choice == 1:
            tokenizer_json = {"model": {}}
        elif choice == 2:
            tokenizer_json = {"model": None}
        else:
            tokenizer_json = {"model": {"type": rng.choice(
                ["Unigram", "WordPiece", "BPE", "ByteLevel", "", None, 0])}}
        cases.append({"name": f"seed-{seed}-{trial}", "tokenizer_json": tokenizer_json})

with tempfile.TemporaryDirectory() as temporary:
    for index, case in enumerate(cases):
        directory = Path(temporary) / str(index)
        directory.mkdir()
        (directory / "tokenizer.json").write_text(json.dumps(case["tokenizer_json"]),
                                                   encoding="utf-8")
        instance = scope["ReferenceNomicBertModel"]()
        instance.dir_model = directory
        try:
            case["expected"] = instance._is_tokenizer_xlmroberta()
            case["expected_error"] = None
        except Exception as error:
            case["expected"] = None
            case["expected_error"] = str(error)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} NomicBERT tokenizer-kind cases from b13726 source")
