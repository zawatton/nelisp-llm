#!/usr/bin/env python3
"""Run b13726 llama-tokenize on get_vocab_base_pre's exact check text."""
import ast
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

SOURCE = Path("/tmp/llama-ref/src/conversion/base.py")
MODEL = Path("/tmp/llama-ref/src/models/ggml-vocab-gpt-2.gguf")
TOKENIZE = Path("/tmp/llama-ref/build/bin/llama-tokenize")
tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
text_cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "TextModel")
method = next(n for n in text_cls.body if isinstance(n, ast.FunctionDef) and n.name == "get_vocab_base_pre")
check_text = next(n.value.value for n in ast.walk(method)
                  if isinstance(n, ast.Assign) and
                  any(isinstance(target, ast.Name) and target.id == "chktxt" for target in n.targets) and
                  isinstance(n.value, ast.Constant) and isinstance(n.value.value, str))
mapping = {}
for node in ast.walk(method):
    if not isinstance(node, ast.If) or not isinstance(node.test, ast.Compare):
        continue
    test = node.test
    if (isinstance(test.left, ast.Name) and test.left.id == "chkhsh" and
        len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq) and len(test.comparators) == 1 and
        isinstance(test.comparators[0], ast.Constant) and isinstance(test.comparators[0].value, str)):
        assignment = next((child for child in node.body if isinstance(child, ast.Assign) and
                           len(child.targets) == 1 and isinstance(child.targets[0], ast.Name) and
                           child.targets[0].id == "res" and isinstance(child.value, ast.Constant)), None)
        if assignment is not None:
            mapping[test.comparators[0].value] = assignment.value.value

result = subprocess.run([str(TOKENIZE), "-m", str(MODEL), "--stdin", "--ids", "--no-bos", "--no-escape"],
                        input=check_text.encode("utf-8"), stdout=subprocess.PIPE,
                        stderr=subprocess.DEVNULL, check=True)
vectors = re.findall(r"\[(.*?)\]", result.stdout.decode("utf-8", "replace"), re.S)
if not vectors:
    raise RuntimeError("b13726 llama-tokenize emitted no ID vector")
ids = [int(item) for item in vectors[-1].split(",") if item.strip()]
hash_text = "[" + ", ".join(map(str, ids)) + "]"
check_hash = hashlib.sha256(hash_text.encode()).hexdigest()
expected = mapping.get(check_hash)
if expected is None:
    raise RuntimeError("b13726 check text hash is absent from get_vocab_base_pre mapping: " + check_hash)
output = {"model": str(MODEL), "hash": check_hash, "expected": expected, "id_count": len(ids)}
Path(sys.argv[1]).write_text(json.dumps(output), encoding="utf-8")
print(f"b13726 check text: ids={len(ids)} hash={check_hash} pre={expected}")
