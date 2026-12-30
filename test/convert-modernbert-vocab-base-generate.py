#!/usr/bin/env python3
"""Execute b13726 ModernBertModel.get_vocab_base on assembled token arrays."""
import ast
import copy
import json
import random
import sys
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/bert.py")
sys.path.insert(0, "/tmp/llama-ref/src/gguf-py")
OUTPUT = Path(sys.argv[1])
tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
klass = next(node for node in tree.body
             if isinstance(node, ast.ClassDef) and node.name == "ModernBertModel")
method = copy.deepcopy(next(node for node in klass.body
                            if isinstance(node, ast.FunctionDef)
                            and node.name == "get_vocab_base"))
for argument in (*method.args.posonlyargs, *method.args.args, *method.args.kwonlyargs):
    argument.annotation = None
method.returns = None
parent = ast.ClassDef(
    name="ReferenceBertModel", bases=[], keywords=[],
    body=[ast.FunctionDef(
        name="get_vocab_base",
        args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="self")],
                           kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=[ast.Return(value=ast.Attribute(value=ast.Name(id="self", ctx=ast.Load()),
                                             attr="base_vocab", ctx=ast.Load()))],
        decorator_list=[])], decorator_list=[])
modern = ast.ClassDef(name="ReferenceModernBertModel",
                      bases=[ast.Name(id="ReferenceBertModel", ctx=ast.Load())], keywords=[],
                      body=[method], decorator_list=[])
scope = {}
import gguf
scope["gguf"] = gguf
exec(compile(ast.fix_missing_locations(ast.Module(body=[parent, modern], type_ignores=[])),
              str(SOURCE), "exec"), scope)

cases = [
    {"name": "mmbert-space", "tokens": [" ", "  ", "   "], "token_types": [4, 4, 4],
     "pre_tokenizer": "mmbert"},
    {"name": "mmbert-mixed", "tokens": ["", "\t", " \t", "word", "  "],
     "token_types": [4, 4, 4, 4, 1], "pre_tokenizer": "mmbert"},
    {"name": "other-pre", "tokens": [" ", "  "], "token_types": [4, 4],
     "pre_tokenizer": "default"},
]
token_pool = ["", " ", "  ", "   ", "\t", " \t", "word", " x", "x ", "  x  ", "▁"]
for seed in range(64):
    rng = random.Random(seed)
    for trial in range(20):
        size = rng.randrange(0, 12)
        cases.append({"name": f"seed-{seed}-{trial}",
                      "tokens": [rng.choice(token_pool) for _ in range(size)],
                      "token_types": [rng.choice([1, 2, 3, 4, 5]) for _ in range(size)],
                      "pre_tokenizer": rng.choice(["mmbert", "default", "gpt-2", ""] )})

for case in cases:
    model = scope["ReferenceModernBertModel"]()
    model.base_vocab = (list(case["tokens"]),
                        [gguf.TokenType(value) for value in case["token_types"]],
                        case["pre_tokenizer"])
    tokens, token_types, pre = model.get_vocab_base()
    case["expected"] = [tokens, [int(value) for value in token_types], pre]

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(cases, separators=(",", ":")), encoding="utf-8")
print(f"generated {len(cases)} ModernBERT base-vocab cases from b13726")
