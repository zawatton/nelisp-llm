#!/usr/bin/env python3
"""Generate/check the get_vocab_base_pre hash map from b13726 AST."""
import ast
import json
import random
import sys
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/base.py")
DATA = Path("lisp/nl-llm-convert-pretokenizer-data.el")
tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "TextModel")
method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "get_vocab_base_pre")
mapping = {}
check_text = next(node.value.value for node in ast.walk(method)
                  if isinstance(node, ast.Assign) and
                  any(isinstance(target, ast.Name) and target.id == "chktxt" for target in node.targets) and
                  isinstance(node.value, ast.Constant) and isinstance(node.value.value, str))
for node in ast.walk(method):
    if not isinstance(node, ast.If) or not isinstance(node.test, ast.Compare):
        continue
    test = node.test
    if not (isinstance(test.left, ast.Name) and test.left.id == "chkhsh" and
            len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq) and len(test.comparators) == 1 and
            isinstance(test.comparators[0], ast.Constant) and isinstance(test.comparators[0].value, str)):
        continue
    assignment = next((child for child in node.body if isinstance(child, ast.Assign) and
                       len(child.targets) == 1 and isinstance(child.targets[0], ast.Name) and
                       child.targets[0].id == "res" and isinstance(child.value, ast.Constant)), None)
    if assignment is not None:
        mapping[test.comparators[0].value] = assignment.value.value

data_lines = [";;; nl-llm-convert-pretokenizer-data.el --- generated from b13726 -*- lexical-binding: t; -*-;",
              ";; Ported from llama.cpp, MIT, Copyright (c) 2023-2026 The ggml authors.",
              f"(defconst nl-llm-convert-pretokenizer-check-text {json.dumps(check_text, ensure_ascii=False)}",
              "  \"Reference check text for `TextModel.get_vocab_base_pre'.\")",
              "(defconst nl-llm-convert-pretokenizer-hash-map",
              "  (let ((table (make-hash-table :test 'equal)))"]
for key, value in mapping.items():
    data_lines.append(f'    (puthash "{key}" "{value}" table)')
data_lines += ["    table)", "  \"b13726 tokenizer check-text hash to tokenizer.ggml.pre mapping.\")",
               "(provide 'nl-llm-convert-pretokenizer-data)",
               ";;; nl-llm-convert-pretokenizer-data.el ends here", ""]
data_text = "\n".join(data_lines)
if "--check" in sys.argv:
    if not DATA.exists() or DATA.read_text(encoding="utf-8") != data_text:
        raise SystemExit("generated pre-tokenizer map differs from b13726 source")
    print(f"{len(mapping)} pre-tokenizer hashes match b13726 source")
    raise SystemExit(0)

case_path = Path(sys.argv[1])
cases = [("registered", key) for key in mapping]
cases += [("hand-unknown", value) for value in ["", "0" * 64, "f" * 64, "not-a-hash",
                                                "B6E8E1518DC4305BE2FE39C313ED643381C4DA5DB34A98F6A04C093F8AFBE99B"]]
for seed in range(64):
    rng = random.Random(seed)
    for _ in range(16):
        shape = rng.randrange(5)
        if shape == 0:
            value = "".join(rng.choice("0123456789abcdef") for _ in range(64))
        elif shape == 1:
            value = "".join(rng.choice("0123456789ABCDEF") for _ in range(64))
        elif shape == 2:
            value = rng.choice(list(mapping))
        elif shape == 3:
            value = "".join(rng.choice("ghijklmnopqrstuvwxyz") for _ in range(64))
        else:
            value = "".join(rng.choice("0123456789abcdef") for _ in range(rng.randrange(0, 80)))
        cases.append((f"seed-{seed}", value))
DATA.write_text(data_text, encoding="utf-8")
case_data = [{"source": source, "hash": value, "expected": mapping.get(value)}
             for source, value in cases]
case_path.write_text(json.dumps(case_data), encoding="utf-8")
print(f"generated {len(mapping)} source hashes and {len(case_data)} lookup cases")
