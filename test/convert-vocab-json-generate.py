#!/usr/bin/env python3
"""Build a GPT-2 tokenizer.json from b13726 and derive its expected hash."""
import ast
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

from gguf import GGUFReader

MODEL = Path("/tmp/llama-ref/src/models/ggml-vocab-gpt-2.gguf")
TOKENIZE = Path("/tmp/llama-ref/build/bin/llama-tokenize")
SOURCE = Path("/tmp/llama-ref/src/conversion/base.py")
tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
text_cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "TextModel")
method = next(n for n in text_cls.body if isinstance(n, ast.FunctionDef) and n.name == "get_vocab_base_pre")
check_text = next(n.value.value for n in ast.walk(method)
                  if isinstance(n, ast.Assign) and
                  any(isinstance(t, ast.Name) and t.id == "chktxt" for t in n.targets) and
                  isinstance(n.value, ast.Constant) and isinstance(n.value.value, str))
known = {}
for node in ast.walk(method):
    if isinstance(node, ast.If) and isinstance(node.test, ast.Compare):
        test = node.test
        if (isinstance(test.left, ast.Name) and test.left.id == "chkhsh" and
            len(test.comparators) == 1 and isinstance(test.comparators[0], ast.Constant)):
            assignment = next((item for item in node.body if isinstance(item, ast.Assign)
                               and isinstance(item.value, ast.Constant)
                               and len(item.targets) == 1
                               and isinstance(item.targets[0], ast.Name)
                               and item.targets[0].id == "res"), None)
            if assignment:
                known[test.comparators[0].value] = assignment.value.value

reader = GGUFReader(str(MODEL))
tokens = reader.get_field("tokenizer.ggml.tokens").contents()
merges = reader.get_field("tokenizer.ggml.merges").contents()
vocab = {}
for token_id, token in enumerate(tokens):
    if token in vocab:
        raise RuntimeError(f"duplicate GPT-2 token spelling in GGUF at {token_id}")
    vocab[token] = token_id
tokenizer_json = {
    "version": "1.0", "truncation": None, "padding": None,
    "added_tokens": [], "normalizer": None,
    "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False,
                      "trim_offsets": True, "use_regex": True},
    "post_processor": None, "decoder": {"type": "ByteLevel", "add_prefix_space": True,
                                         "trim_offsets": True, "use_regex": True},
    "model": {"type": "BPE", "dropout": None, "unk_token": None,
              "continuing_subword_prefix": "", "end_of_word_suffix": "",
              "fuse_unk": False, "byte_fallback": False, "vocab": vocab,
              "merges": list(merges)},
}
out = Path(sys.argv[1])
tok_path = out.with_suffix(".tokenizer.json")
tok_path.write_text(json.dumps(tokenizer_json, ensure_ascii=False), encoding="utf-8")
result = subprocess.run([str(TOKENIZE), "-m", str(MODEL), "--stdin", "--ids", "--no-bos", "--no-escape"],
                        input=check_text.encode("utf-8"), stdout=subprocess.PIPE,
                        stderr=subprocess.DEVNULL, check=True)
vectors = re.findall(r"\[(.*?)\]", result.stdout.decode("utf-8", "replace"), re.S)
if not vectors:
    raise RuntimeError("b13726 emitted no check-text token IDs")
ids = [int(item) for item in vectors[-1].split(",") if item.strip()]
hash_text = "[" + ", ".join(map(str, ids)) + "]"
check_hash = hashlib.sha256(hash_text.encode()).hexdigest()
expected = known.get(check_hash)
if expected is None:
    raise RuntimeError("check hash missing from b13726 get_vocab_base_pre: " + check_hash)
out.write_text(json.dumps({"tokenizer_json": str(tok_path), "expected": expected,
                           "hash": check_hash, "id_count": len(ids)}), encoding="utf-8")
print(f"generated GPT-2 tokenizer.json from b13726: {len(tokens)} tokens, {len(merges)} merges, pre={expected}")
