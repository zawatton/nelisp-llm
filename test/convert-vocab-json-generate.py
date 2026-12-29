#!/usr/bin/env python3
"""Build a GPT-2 tokenizer.json from b13726 and derive its expected hash."""
import ast
import hashlib
import json
import random
import re
import subprocess
import sys
from pathlib import Path

from gguf import GGUFReader
import gguf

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

text_model = text_cls
base_method = next(n for n in text_model.body if isinstance(n, ast.FunctionDef)
                   and n.name == "get_vocab_base")
base_loop = next(n for n in base_method.body if isinstance(n, ast.For)
                 and isinstance(n.iter, ast.Call) and isinstance(n.iter.func, ast.Name)
                 and n.iter.func.id == "range")
special_method = next(n for n in text_model.body if isinstance(n, ast.FunctionDef)
                      and n.name == "does_token_look_special")

def run_base_reference(case):
    class FakeTokenizer:
        def encode(self, token, add_special_tokens=False):
            return token
        def decode(self, token):
            return case["decode"].get(token, token)
    class FakeModel:
        tokenizer = FakeTokenizer()
    ns = {
        "gguf": gguf, "self": None, "tokenizer": FakeModel.tokenizer,
        "logger": type("Log", (), {"info": staticmethod(lambda *a: None)})(),
        "vocab_size": case["size"],
        "reverse_vocab": {int(i): t for t, i in case["vocab"]},
        "added_vocab": {t: i for t, i in case["added"]},
        "added_tokens_decoder": {int(i): type("Added", (), meta)()
                                 for i, meta in case["decoder"]},
        "tokens": [], "toktypes": [],
    }
    fn = ast.FunctionDef(name="run", args=ast.arguments(posonlyargs=[], args=[], kwonlyargs=[],
                         kw_defaults=[], defaults=[]), body=[base_loop, ast.Return(ast.Tuple(
                         elts=[ast.Name("tokens", ast.Load()), ast.Name("toktypes", ast.Load())],
                         ctx=ast.Load()))], decorator_list=[])
    klass = ast.ClassDef(name="Probe", bases=[], keywords=[], body=[special_method], decorator_list=[])
    module = ast.fix_missing_locations(ast.Module(body=[klass, fn], type_ignores=[]))
    exec(compile(module, str(SOURCE), "exec"), ns)
    ns["self"] = ns["Probe"]()
    tokens, types = ns["run"]()
    return tokens, [int(value) for value in types]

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
synthetic = []
vocab_dir = out.parent / "convert-vocab-json-synthetic"
vocab_dir.mkdir(parents=True, exist_ok=True)
atoms = ["ordinary", "<|start|>", "<unused8>", "▁word", "user", "<pad>", "é", "🦙"]
for seed in range(48):
    rng = random.Random(seed)
    shape = seed % 8
    count = rng.randrange(3, 12)
    vocab_entries = []
    for i in range(count):
        token = rng.choice(atoms) + str(i) if shape in (0, 3, 6) else f"piece-{seed}-{i}"
        vocab_entries.append([token, i + (1 if shape in (2, 7) and i > 1 else 0)])
    added = []
    decoder = []
    decode = {}
    added_json = []
    for token, ident in vocab_entries:
        if rng.randrange(3) == 0:
            normalized = bool(rng.randrange(2))
            special = bool(rng.randrange(2))
            added.append([token, ident])
            decoder.append([ident, {"normalized": normalized, "special": special}])
            added_json.append({"id": ident, "content": token, "special": special,
                               "normalized": normalized})
            if not normalized:
                decode[token] = rng.choice([token, "decoded-" + token,
                                            token.replace("▁", " ")])
    size = max(ident for _, ident in vocab_entries) + rng.randrange(1, 4)
    ref_case = {"vocab": vocab_entries, "size": size, "added": added,
                "decoder": decoder, "decode": decode}
    ref_case["tokens"], ref_case["types"] = run_base_reference(ref_case)
    small_path = vocab_dir / f"seed-{seed}.json"
    small_path.write_text(json.dumps({
        "model": {"type": "BPE", "vocab": dict(vocab_entries),
                  "merges": [f"piece-{seed}-0 piece-{seed}-1"]},
        "added_tokens": added_json,
    }, ensure_ascii=False), encoding="utf-8")
    synthetic.append({"tokenizer_json": str(small_path), "size": size,
                      "decode": decode, "tokens": ref_case["tokens"],
                      "types": ref_case["types"]})
out.write_text(json.dumps({"tokenizer_json": str(tok_path), "expected": expected,
                           "hash": check_hash, "id_count": len(ids),
                           "synthetic": synthetic}), encoding="utf-8")
print(f"generated GPT-2 tokenizer.json from b13726: {len(tokens)} tokens, {len(merges)} merges, pre={expected}")
print(f"generated {len(synthetic)} added-token JSON cases from b13726 source loop")
