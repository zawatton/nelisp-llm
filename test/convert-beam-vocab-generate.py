#!/usr/bin/env python3
"""Execute b13726 BeamModel.set_vocab with a test tokenizer adapter."""
import ast
import copy
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

SOURCE = Path("/tmp/llama-ref/src/conversion/beam.py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body
             if isinstance(node, ast.ClassDef) and node.name == "BeamModel")
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef)
                            and node.name == "set_vocab"))
for node in ast.walk(method):
    if isinstance(node, ast.ImportFrom) and node.module == "transformers":
        node.module = None
        node.names = []
        node.level = 0

class RewriteImport(ast.NodeTransformer):
    def visit_ImportFrom(self, node):
        if node.module is None and not node.names:
            return ast.Assign(targets=[ast.Name(id="AutoTokenizer", ctx=ast.Store())],
                              value=ast.Name(id="TEST_AUTO_TOKENIZER", ctx=ast.Load()))
        return node

method = RewriteImport().visit(method)
parent = ast.ClassDef(name="ReferenceParent", bases=[], keywords=[], body=[ast.Pass()],
                      decorator_list=[])
beam = ast.ClassDef(name="ReferenceBeamModel",
                    bases=[ast.Name(id="ReferenceParent", ctx=ast.Load())], keywords=[],
                    body=[method], decorator_list=[])
module = ast.fix_missing_locations(ast.Module(body=[parent, beam], type_ignores=[]))
scope = {}
exec(compile(module, str(SOURCE), "exec"), scope)
reference_method = scope["ReferenceBeamModel"].set_vocab

class Writer:
    def __init__(self):
        self.calls = []

    def add_eot_token_id(self, token_id):
        self.calls.append(["add_eot_token_id", token_id])

values = [None, -5, -1, 0, 1, 2**31, True, False, 0.0, 1.0, "7", "", [], [2]]
cases = [{"name": f"hand-{i}", "return_id": value} for i, value in enumerate(values)]
cases.append({"name": "missing-tokenizer", "return_id": 1, "tokenizer_is_none": True})
for seed in range(64):
    rng = random.Random(seed)
    for trial in range(20):
        shape = rng.randrange(6)
        if shape == 0:
            value = rng.randrange(0, 2**40)
        elif shape == 1:
            value = -rng.randrange(1, 2**20)
        elif shape == 2:
            value = rng.choice([True, False])
        elif shape == 3:
            value = rng.choice([0.0, 1.5, -1.0, "3", "<|return|>"])
        elif shape == 4:
            value = rng.choice([None, [], [rng.randrange(0, 4)], {}])
        else:
            value = rng.randrange(0, 10**6)
        cases.append({"name": f"seed-{seed}-{trial}", "return_id": value})

for case in cases:
    token = None if case.get("tokenizer_is_none") else SimpleNamespace(
        convert_tokens_to_ids=lambda _name, value=case["return_id"]: value)
    scope["TEST_AUTO_TOKENIZER"] = SimpleNamespace(
        from_pretrained=lambda _path, tok=token: tok)
    writer = Writer()
    model = SimpleNamespace(
        _set_vocab_gpt2=lambda: writer.calls.append(["set_vocab_gpt2"]),
        dir_model="reference-model-dir", gguf_writer=writer)
    try:
        reference_method(model)
        case["expected_error"] = None
    except Exception as error:
        case["expected_error"] = str(error)
    case["expected_calls"] = writer.calls

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} Beam vocabulary cases from b13726 source")
